use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::{Map, Number, Value};
use std::fmt;

pub(crate) struct Strict(pub Value);

impl<'de> Deserialize<'de> for Strict {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(JsonVisitor).map(Self)
    }
}

struct JsonVisitor;

impl<'de> Visitor<'de> for JsonVisitor {
    type Value = Value;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("JSON without duplicate keys")
    }

    fn visit_bool<E>(self, value: bool) -> Result<Value, E> {
        Ok(Value::Bool(value))
    }

    fn visit_i64<E>(self, value: i64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_u64<E>(self, value: u64) -> Result<Value, E> {
        Ok(Value::Number(value.into()))
    }

    fn visit_str<E>(self, value: &str) -> Result<Value, E> {
        Ok(Value::String(value.to_owned()))
    }

    fn visit_unit<E>(self) -> Result<Value, E> {
        Ok(Value::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut sequence: A) -> Result<Value, A::Error> {
        let mut values = Vec::new();
        while let Some(Strict(value)) = sequence.next_element()? {
            values.push(value);
        }
        Ok(Value::Array(values))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> Result<Value, A::Error> {
        let mut values = Map::new();
        while let Some(key) = entries.next_key()? {
            match key {
                Key::Number => {
                    let raw: String = entries.next_value()?;
                    return raw
                        .parse::<Number>()
                        .map(Value::Number)
                        .map_err(de::Error::custom);
                }
                Key::Object(key) => {
                    if values.contains_key(&key) {
                        return Err(de::Error::custom("duplicate keys in parent-session state"));
                    }
                    values.insert(key, entries.next_value::<Strict>()?.0);
                }
            }
        }
        Ok(Value::Object(values))
    }
}

enum Key {
    Object(String),
    Number,
}

impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        // serde_json's arbitrary-precision number visitor presents a synthetic
        // map key. Real object keys support a newtype wrapper. A literal key
        // named like the number token still goes through visit_newtype_struct.
        deserializer.deserialize_newtype_struct("registry object key", KeyVisitor)
    }
}

struct KeyVisitor;

impl<'de> Visitor<'de> for KeyVisitor {
    type Value = Key;

    fn expecting(&self, formatter: &mut fmt::Formatter) -> fmt::Result {
        formatter.write_str("a JSON key")
    }

    fn visit_newtype_struct<D: Deserializer<'de>>(self, deserializer: D) -> Result<Key, D::Error> {
        String::deserialize(deserializer).map(Key::Object)
    }

    fn visit_borrowed_str<E: de::Error>(self, value: &'de str) -> Result<Key, E> {
        if value == "$serde_json::private::Number" {
            Ok(Key::Number)
        } else {
            Err(E::custom("invalid number token"))
        }
    }
}

pub(crate) fn disk_bytes(value: &Value) -> Vec<u8> {
    let mut bytes = serde_json::to_vec_pretty(value).expect("Value serializes as JSON");
    bytes.push(b'\n');
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::hint::black_box;

    #[test]
    fn strict_parse_preserves_large_numbers_and_literal_number_token() {
        let raw = r#"{"$serde_json::private::Number":12345678901234567890123456789,"float":-1.2,"zero":0}"#;
        let value = serde_json::from_str::<Strict>(raw).unwrap().0;
        assert_eq!(serde_json::to_string(&value).unwrap(), raw);
        assert!(serde_json::from_str::<Strict>(r#"{"nested":[{"x":1,"\u0078":2}]}"#).is_err());
    }

    #[test]
    #[ignore = "requires the parent_profile.py seeded v2 parents directory"]
    fn registry_primitives() {
        fn cpu() -> f64 {
            let mut value = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // This ignored benchmark is single-threaded.
            assert_eq!(
                unsafe { libc::clock_gettime(libc::CLOCK_PROCESS_CPUTIME_ID, &mut value) },
                0
            );
            value.tv_sec as f64 + value.tv_nsec as f64 / 1e9
        }

        fn best<T>(mut operation: impl FnMut() -> T) -> (f64, T) {
            let mut best = f64::INFINITY;
            let mut last = None;
            for _ in 0..5 {
                let started = cpu();
                let result = black_box(operation());
                best = best.min(cpu() - started);
                last = Some(result);
            }
            (best, last.unwrap())
        }

        let dir =
            std::env::var_os("TL_REGISTRY_PRIMITIVES_STATE").expect("seeded parents directory");
        let mut paths: Vec<_> = fs::read_dir(dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .collect();
        paths.sort();
        let (read, buffers) = best(|| {
            paths
                .iter()
                .map(|path| fs::read(path).unwrap())
                .collect::<Vec<_>>()
        });
        let (utf8, _) = best(|| {
            buffers
                .iter()
                .map(|b| std::str::from_utf8(b).unwrap().len())
                .sum::<usize>()
        });
        let (parse, values) = best(|| {
            buffers
                .iter()
                .map(|b| serde_json::from_slice::<Strict>(b).unwrap().0)
                .collect::<Vec<_>>()
        });
        let (clone, copy) = best(|| values.clone());
        let (compare, equal) = best(|| black_box(&copy) == black_box(&values));
        assert!(equal);
        let largest = buffers
            .iter()
            .enumerate()
            .max_by_key(|(_, b)| b.len())
            .unwrap()
            .0;
        let (serialize, bytes) = best(|| disk_bytes(&values[largest]));
        println!(
            "{}",
            serde_json::json!({
                "records": values.len(),
                "total_bytes": buffers.iter().map(Vec::len).sum::<usize>(),
                "largest_bytes": bytes.len(),
                "read_all_seconds": read,
                "utf8_all_seconds": utf8,
                "parse_all_seconds": parse,
                "clone_all_seconds": clone,
                "compare_all_seconds": compare,
                "serialize_largest_seconds": serialize
            })
        );
    }
}
