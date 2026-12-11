//! Parsing a serialized D3D12 root signature (the blob `root::create`
//! stores) into its exact per-parameter layout, with no game run.
//!
//! The blob is a DXBC container holding one `RTS0` chunk. Chunk layout,
//! measured from host `D3D12SerializeRootSignature` output for
//! sentinel-valued signatures (the unit tests carry those exact word
//! sequences as fixtures):
//!
//! - header (6 words): version (1), parameter count, parameter offset,
//!   static sampler count, static sampler offset, flags. Offsets are
//!   from the start of the chunk data.
//! - parameters: 12-byte entries (type, shader visibility, data
//!   offset). Payloads: 32-bit constants are 3 words (shader register,
//!   register space, value count); a root CBV/SRV/UAV descriptor is
//!   2 words (shader register, register space); a descriptor table is
//!   a word count, a word offset to its ranges, then 20-byte ranges.
//! - static samplers: 52-byte entries in `D3D12_STATIC_SAMPLER_DESC`
//!   field order.

/// One root parameter, with the shader visibility it was declared for.
#[derive(Clone, Debug, PartialEq)]
pub struct Parameter {
    pub shader_visibility: u32,
    pub kind: ParameterKind,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ParameterKind {
    DescriptorTable { ranges: Vec<DescriptorRange> },
    Constants { shader_register: u32, register_space: u32, num_32bit_values: u32 },
    CbV { shader_register: u32, register_space: u32 },
    Srv { shader_register: u32, register_space: u32 },
    Uav { shader_register: u32, register_space: u32 },
}

/// One descriptor range in a descriptor table parameter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorRange {
    pub range_type: u32,
    pub num_descriptors: u32,
    pub base_shader_register: u32,
    pub register_space: u32,
    pub offset_in_descriptors_from_table_start: u32,
}

/// One static sampler, in serialized field order.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StaticSampler {
    pub filter: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub mip_lod_bias: f32,
    pub max_anisotropy: u32,
    pub comparison_func: u32,
    pub border_color: u32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub shader_register: u32,
    pub register_space: u32,
    pub shader_visibility: u32,
}

/// A parsed root signature: the static layout the title created.
#[derive(Clone, Debug, PartialEq)]
pub struct Parsed {
    pub version: u32,
    pub flags: u32,
    pub parameters: Vec<Parameter>,
    pub static_samplers: Vec<StaticSampler>,
}

impl Parsed {
    /// Total 32-bit values across all `Constants` parameters.
    pub fn constants_dwords(&self) -> u32 {
        self.parameters
            .iter()
            .map(|p| match &p.kind {
                ParameterKind::Constants { num_32bit_values, .. } => *num_32bit_values,
                _ => 0,
            })
            .fold(0u32, |acc, n| acc.saturating_add(n))
    }

    /// Root CBV/SRV/UAV descriptor parameters. Each is one guest
    /// pointer the host layout carries as an 8-byte device address.
    pub fn root_descriptor_count(&self) -> u32 {
        self.parameters
            .iter()
            .filter(|p| {
                matches!(
                    p.kind,
                    ParameterKind::CbV { .. } | ParameterKind::Srv { .. } | ParameterKind::Uav { .. }
                )
            })
            .count() as u32
    }

    /// Bytes the root arguments occupy in a push-constant layout:
    /// constants at 4 bytes per value, root descriptors at 8 bytes
    /// per address. The 5070 Ti allows 256 (`maxPushConstantsSize`).
    pub fn push_constant_bytes(&self) -> u32 {
        self.constants_dwords()
            .saturating_mul(4)
            .saturating_add(self.root_descriptor_count().saturating_mul(8))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ParseError {
    /// The blob ends before a field the layout names.
    Truncated { offset: usize, needed: usize, len: usize },
    BadMagic([u8; 4]),
    /// DXBC container version word is not 1.
    UnsupportedDxbcVersion(u32),
    /// Declared total size differs from the slice length.
    SizeMismatch { declared: u32, actual: usize },
    /// No chunk in the offset table is an `RTS0` chunk.
    MissingRootSignatureChunk,
    /// `RTS0` data version is not 1 (1.1/1.2 payloads differ).
    UnsupportedVersion(u32),
    InvalidParameterType { index: usize, value: u32 },
    InvalidRangeType { index: usize, value: u32 },
    /// A parameter or range offset lands outside the chunk.
    OffsetOutOfBounds { offset: u32, chunk_len: usize },
}

fn word(data: &[u8], offset: usize) -> Result<u32, ParseError> {
    let end = offset.checked_add(4).unwrap_or(usize::MAX);
    if end > data.len() {
        return Err(ParseError::Truncated { offset, needed: 4, len: data.len() });
    }
    Ok(u32::from_le_bytes(data[offset..end].try_into().unwrap()))
}

fn fword(data: &[u8], offset: usize) -> Result<f32, ParseError> {
    Ok(f32::from_bits(word(data, offset)?))
}

/// Offset arithmetic against the chunk, keeping every read in bounds.
fn checked_base(offset: u32, chunk_len: usize) -> Result<usize, ParseError> {
    let base = offset as usize;
    if base > chunk_len {
        return Err(ParseError::OffsetOutOfBounds { offset, chunk_len });
    }
    Ok(base)
}

fn need(base: usize, bytes: usize, chunk_len: usize, offset: u32) -> Result<(), ParseError> {
    if base.checked_add(bytes).is_none_or(|end| end > chunk_len) {
        return Err(ParseError::OffsetOutOfBounds { offset, chunk_len });
    }
    Ok(())
}

/// Parse one serialized root signature blob (DXBC with an `RTS0` chunk).
pub fn parse(blob: &[u8]) -> Result<Parsed, ParseError> {
    if blob.len() < 4 {
        return Err(ParseError::Truncated { offset: 0, needed: 4, len: blob.len() });
    }
    let magic: [u8; 4] = blob[..4].try_into().unwrap();
    if magic != *b"DXBC" {
        return Err(ParseError::BadMagic(magic));
    }
    let dxbc_version = word(blob, 20)?;
    if dxbc_version != 1 {
        return Err(ParseError::UnsupportedDxbcVersion(dxbc_version));
    }
    let declared_size = word(blob, 24)?;
    if declared_size as usize != blob.len() {
        return Err(ParseError::SizeMismatch { declared: declared_size, actual: blob.len() });
    }
    let chunk_count = word(blob, 28)? as usize;
    // Chunk offset table follows the 32-byte header.
    for i in 0..chunk_count {
        let table_offset = 32usize.checked_add(i * 4).unwrap_or(usize::MAX);
        let chunk_offset = word(blob, table_offset)? as usize;
        if word(blob, chunk_offset)? != u32::from_le_bytes(*b"RTS0") {
            continue;
        }
        let chunk_size = word(blob, chunk_offset + 4)? as usize;
        let data_start = chunk_offset + 8;
        let data_end = data_start.checked_add(chunk_size).unwrap_or(usize::MAX);
        if data_end > blob.len() {
            return Err(ParseError::Truncated {
                offset: data_start,
                needed: chunk_size,
                len: blob.len(),
            });
        }
        return parse_rts0(&blob[data_start..data_end]);
    }
    Err(ParseError::MissingRootSignatureChunk)
}

fn parse_rts0(data: &[u8]) -> Result<Parsed, ParseError> {
    let version = word(data, 0)?;
    if version != 1 {
        return Err(ParseError::UnsupportedVersion(version));
    }
    let num_parameters = word(data, 4)? as usize;
    let parameters_offset = word(data, 8)?;
    let num_samplers = word(data, 12)? as usize;
    let samplers_offset = word(data, 16)?;
    let flags = word(data, 20)?;

    let entries = checked_base(parameters_offset, data.len())?;
    need(entries, num_parameters * 12, data.len(), parameters_offset)?;

    let mut parameters = Vec::with_capacity(num_parameters);
    for index in 0..num_parameters {
        let entry = entries + index * 12;
        let parameter_type = word(data, entry)?;
        let shader_visibility = word(data, entry + 4)?;
        let data_offset = word(data, entry + 8)?;
        let payload = checked_base(data_offset, data.len())?;
        let kind = match parameter_type {
            0 => {
                need(payload, 8, data.len(), data_offset)?;
                let num_ranges = word(data, payload)? as usize;
                let ranges_offset = word(data, payload + 4)?;
                let ranges_base = checked_base(ranges_offset, data.len())?;
                need(ranges_base, num_ranges * 20, data.len(), ranges_offset)?;
                let mut ranges = Vec::with_capacity(num_ranges);
                for range_index in 0..num_ranges {
                    let range = ranges_base + range_index * 20;
                    let range_type = word(data, range)?;
                    if range_type > 3 {
                        return Err(ParseError::InvalidRangeType { index: range_index, value: range_type });
                    }
                    ranges.push(DescriptorRange {
                        range_type,
                        num_descriptors: word(data, range + 4)?,
                        base_shader_register: word(data, range + 8)?,
                        register_space: word(data, range + 12)?,
                        offset_in_descriptors_from_table_start: word(data, range + 16)?,
                    });
                }
                ParameterKind::DescriptorTable { ranges }
            }
            1 => {
                need(payload, 12, data.len(), data_offset)?;
                ParameterKind::Constants {
                    shader_register: word(data, payload)?,
                    register_space: word(data, payload + 4)?,
                    num_32bit_values: word(data, payload + 8)?,
                }
            }
            2 => {
                need(payload, 8, data.len(), data_offset)?;
                ParameterKind::CbV {
                    shader_register: word(data, payload)?,
                    register_space: word(data, payload + 4)?,
                }
            }
            3 => {
                need(payload, 8, data.len(), data_offset)?;
                ParameterKind::Srv {
                    shader_register: word(data, payload)?,
                    register_space: word(data, payload + 4)?,
                }
            }
            4 => {
                need(payload, 8, data.len(), data_offset)?;
                ParameterKind::Uav {
                    shader_register: word(data, payload)?,
                    register_space: word(data, payload + 4)?,
                }
            }
            value => return Err(ParseError::InvalidParameterType { index, value }),
        };
        parameters.push(Parameter { shader_visibility, kind });
    }

    let samplers = checked_base(samplers_offset, data.len())?;
    need(samplers, num_samplers * 52, data.len(), samplers_offset)?;
    let mut static_samplers = Vec::with_capacity(num_samplers);
    for i in 0..num_samplers {
        let s = samplers + i * 52;
        static_samplers.push(StaticSampler {
            filter: word(data, s)?,
            address_u: word(data, s + 4)?,
            address_v: word(data, s + 8)?,
            address_w: word(data, s + 12)?,
            mip_lod_bias: fword(data, s + 16)?,
            max_anisotropy: word(data, s + 20)?,
            comparison_func: word(data, s + 24)?,
            border_color: word(data, s + 28)?,
            min_lod: fword(data, s + 32)?,
            max_lod: fword(data, s + 36)?,
            shader_register: word(data, s + 40)?,
            register_space: word(data, s + 44)?,
            shader_visibility: word(data, s + 48)?,
        });
    }

    Ok(Parsed { version, flags, parameters, static_samplers })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wrap_rts0(words: &[u32]) -> Vec<u8> {
        let mut blob = Vec::new();
        blob.extend_from_slice(b"DXBC");
        blob.extend_from_slice(&[0u8; 16]);
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&0u32.to_le_bytes()); // size, patched below
        blob.extend_from_slice(&1u32.to_le_bytes());
        blob.extend_from_slice(&36u32.to_le_bytes());
        blob.extend_from_slice(b"RTS0");
        blob.extend_from_slice(&((words.len() * 4) as u32).to_le_bytes());
        for w in words {
            blob.extend_from_slice(&w.to_le_bytes());
        }
        let size = blob.len() as u32;
        blob[24..28].copy_from_slice(&size.to_le_bytes());
        blob
    }

    /// Host serializer output for one constants parameter
    /// (register 11, space 22, 33 values, visibility all), no samplers.
    const MINIMAL: &[u32] = &[1, 1, 24, 0, 48, 0, 1, 0, 36, 11, 22, 33];

    /// Host serializer output for constants + CBV + SRV + UAV +
    /// table(2 ranges), one static sampler, flags 17. Word-for-word
    /// the sentinel dump this layout was measured from.
    const FULL: &[u32] = &[
        1, 5, 24, 1, 168, 17,
        1, 5, 84, 2, 1, 96, 3, 0, 104, 4, 4, 112, 0, 5, 120,
        11, 22, 33, 101, 102, 201, 202, 301, 302,
        2, 128, 0, 401, 402, 403, 404, 1, 501, 502, 503, 504,
        21, 3, 2, 1, 0x4178_0000, 16, 4, 1, 0x3fa0_0000, 0x411c_0000, 71, 72, 5,
    ];

    #[test]
    fn minimal_constants_blob_parses() {
        let p = parse(&wrap_rts0(MINIMAL)).unwrap();
        assert_eq!(p.version, 1);
        assert_eq!(p.flags, 0);
        assert_eq!(p.parameters.len(), 1);
        assert_eq!(p.parameters[0].shader_visibility, 0);
        assert_eq!(
            p.parameters[0].kind,
            ParameterKind::Constants { shader_register: 11, register_space: 22, num_32bit_values: 33 }
        );
        assert!(p.static_samplers.is_empty());
        assert_eq!(p.constants_dwords(), 33);
        assert_eq!(p.root_descriptor_count(), 0);
        assert_eq!(p.push_constant_bytes(), 132);
    }

    #[test]
    fn full_blob_parses_every_parameter_and_sampler() {
        let p = parse(&wrap_rts0(FULL)).unwrap();
        assert_eq!(p.flags, 17);
        assert_eq!(p.parameters.len(), 5);
        assert_eq!(p.parameters[0].shader_visibility, 5);
        assert_eq!(
            p.parameters[0].kind,
            ParameterKind::Constants { shader_register: 11, register_space: 22, num_32bit_values: 33 }
        );
        assert_eq!(p.parameters[1].kind, ParameterKind::CbV { shader_register: 101, register_space: 102 });
        assert_eq!(p.parameters[2].kind, ParameterKind::Srv { shader_register: 201, register_space: 202 });
        assert_eq!(p.parameters[3].shader_visibility, 4);
        assert_eq!(p.parameters[3].kind, ParameterKind::Uav { shader_register: 301, register_space: 302 });
        match &p.parameters[4].kind {
            ParameterKind::DescriptorTable { ranges } => {
                assert_eq!(ranges.len(), 2);
                assert_eq!(
                    ranges[0],
                    DescriptorRange {
                        range_type: 0,
                        num_descriptors: 401,
                        base_shader_register: 402,
                        register_space: 403,
                        offset_in_descriptors_from_table_start: 404,
                    }
                );
                assert_eq!(ranges[1].range_type, 1);
                assert_eq!(ranges[1].num_descriptors, 501);
                assert_eq!(ranges[1].offset_in_descriptors_from_table_start, 504);
            }
            other => panic!("expected descriptor table, got {other:?}"),
        }
        let s = &p.static_samplers[0];
        assert_eq!((s.filter, s.address_u, s.address_v, s.address_w), (21, 3, 2, 1));
        assert_eq!(s.mip_lod_bias, 15.5);
        assert_eq!(s.max_anisotropy, 16);
        assert_eq!((s.comparison_func, s.border_color), (4, 1));
        assert_eq!((s.min_lod, s.max_lod), (1.25, 9.75));
        assert_eq!((s.shader_register, s.register_space, s.shader_visibility), (71, 72, 5));
        assert_eq!(p.constants_dwords(), 33);
        assert_eq!(p.root_descriptor_count(), 3);
        assert_eq!(p.push_constant_bytes(), 132 + 24);
    }

    #[test]
    fn push_budget_example_fits_256() {
        // 40 constant dwords (160 bytes) + 8 root CBVs (64 bytes) = 224.
        let mut words: Vec<u32> = vec![1, 9, 24, 0, 0, 0];
        let payloads_start = 24 + 9 * 12;
        words.push(1); // constants entry: type, visibility, offset
        words.push(0);
        words.push(payloads_start as u32);
        for i in 0..8u32 {
            words.push(2); // CBV entry
            words.push(0);
            words.push((payloads_start + 12 + (i as usize) * 8) as u32);
        }
        words.push(0);
        words.push(0);
        words.push(40);
        for i in 0..8u32 {
            words.push(50 + i);
            words.push(0);
        }
        words[4] = (words.len() * 4) as u32; // sampler offset = end
        let p = parse(&wrap_rts0(&words)).unwrap();
        assert_eq!(p.push_constant_bytes(), 224);
        assert!(p.push_constant_bytes() <= 256);
    }

    #[test]
    fn empty_signature_parses() {
        let p = parse(&wrap_rts0(&[1, 0, 24, 0, 24, 0])).unwrap();
        assert!(p.parameters.is_empty());
        assert!(p.static_samplers.is_empty());
        assert_eq!(p.push_constant_bytes(), 0);
    }

    #[test]
    fn malformed_blobs_are_errors_not_panics() {
        assert!(matches!(parse(&[0u8; 8]), Err(ParseError::BadMagic(_))));
        assert!(matches!(parse(&b"DXBC"[..]), Err(ParseError::Truncated { .. })));

        let mut bad_version = MINIMAL.to_vec();
        bad_version[0] = 2;
        assert_eq!(parse(&wrap_rts0(&bad_version)), Err(ParseError::UnsupportedVersion(2)));

        let mut bad_type = MINIMAL.to_vec();
        bad_type[6] = 9;
        assert_eq!(
            parse(&wrap_rts0(&bad_type)),
            Err(ParseError::InvalidParameterType { index: 0, value: 9 })
        );

        let mut bad_offset = MINIMAL.to_vec();
        bad_offset[8] = 1_000_000;
        assert!(matches!(parse(&wrap_rts0(&bad_offset)), Err(ParseError::OffsetOutOfBounds { .. })));

        let mut no_chunk = wrap_rts0(MINIMAL);
        no_chunk[36..40].copy_from_slice(b"XXXX");
        assert_eq!(parse(&no_chunk), Err(ParseError::MissingRootSignatureChunk));

        let mut truncated = wrap_rts0(MINIMAL);
        truncated.truncate(40);
        assert!(parse(&truncated).is_err());
    }
}
