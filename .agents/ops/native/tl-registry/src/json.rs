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
                        return Err(de::Error::custom("duplicate keys in registry state"));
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

    #[test]
    fn strict_parse_preserves_large_numbers_and_literal_number_token() {
        let raw = r#"{"$serde_json::private::Number":12345678901234567890123456789,"float":-1.2,"zero":0}"#;
        let value = serde_json::from_str::<Strict>(raw).unwrap().0;
        assert_eq!(serde_json::to_string(&value).unwrap(), raw);
        assert!(serde_json::from_str::<Strict>(r#"{"nested":[{"x":1,"\u0078":2}]}"#).is_err());
    }
}
