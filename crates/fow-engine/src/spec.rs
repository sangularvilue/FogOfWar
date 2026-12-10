//! Engine spec strings and configuration plumbing.
//!
//! A spec names an engine and optionally sets parameters:
//!
//! ```text
//! greedy                      defaults
//! greedy:temp=0.3,risk=1.5    colon form (command lines)
//! greedy(temp=0.3,risk=1.5)   parenthesised form (what Agent::name() prints)
//! ```
//!
//! Configs are declared with [`engine_config!`], which derives `Default`,
//! parameter parsing, the full `name()` label and the help text.

use std::fmt::Write as _;

/// A parsed spec: engine name plus `key=value` pairs in order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub engine: String,
    pub params: Vec<(String, String)>,
}

impl Spec {
    /// Parses `name`, `name:k=v,...` or `name(k=v,...)`.
    pub fn parse(s: &str) -> Result<Spec, String> {
        let s = s.trim();
        let (name, rest) = match s.find([':', '(']) {
            None => (s, ""),
            Some(i) => {
                let rest = &s[i + 1..];
                let rest = if s.as_bytes()[i] == b'(' {
                    rest.strip_suffix(')')
                        .ok_or_else(|| format!("spec {s:?}: missing ')'"))?
                } else {
                    rest
                };
                (&s[..i], rest)
            }
        };
        let name = name.trim();
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return Err(format!("spec {s:?}: bad engine name {name:?}"));
        }
        let mut params: Vec<(String, String)> = Vec::new();
        for item in rest.split(',').map(str::trim).filter(|x| !x.is_empty()) {
            let (k, v) = item
                .split_once('=')
                .ok_or_else(|| format!("spec {s:?}: expected key=value, got {item:?}"))?;
            let (k, v) = (k.trim(), v.trim());
            if k.is_empty() || v.is_empty() {
                return Err(format!("spec {s:?}: empty key or value in {item:?}"));
            }
            if params.iter().any(|(pk, _)| pk == k) {
                return Err(format!("spec {s:?}: parameter {k:?} given twice"));
            }
            params.push((k.to_string(), v.to_string()));
        }
        Ok(Spec {
            engine: name.to_ascii_lowercase(),
            params,
        })
    }
}

/// One documented parameter: `(key, default value, help)`.
pub type ParamHelp = (&'static str, String, &'static str);

/// A set of named parameters (an engine config or a part of one).
pub trait ParamSet: Clone + Default {
    /// Sets one parameter. `Ok(false)` if the key is unknown to this set.
    fn try_set(&mut self, key: &str, value: &str) -> Result<bool, String>;
    /// Current values, in declaration order.
    fn values(&self) -> Vec<(&'static str, String)>;
    /// Documentation of every parameter, with defaults.
    fn help() -> Vec<ParamHelp>;
}

/// A complete engine configuration.
pub trait EngineConfig: ParamSet {
    /// Engine name in specs (`"greedy"`).
    const ENGINE: &'static str;

    /// Applies `key=value` pairs to the defaults.
    fn from_params(params: &[(String, String)]) -> Result<Self, String> {
        let mut c = Self::default();
        for (k, v) in params {
            if !c.try_set(k, v)? {
                let known: Vec<&str> = Self::help().iter().map(|h| h.0).collect();
                return Err(format!(
                    "{}: unknown parameter {k:?} (known: {})",
                    Self::ENGINE,
                    if known.is_empty() {
                        "none".to_string()
                    } else {
                        known.join(", ")
                    }
                ));
            }
        }
        Ok(c)
    }

    /// Parses a full spec string for this engine (`"greedy:temp=0.3"`) or a
    /// bare parameter list (`"temp=0.3"`).
    fn parse(spec: &str) -> Result<Self, String> {
        if spec.contains(':') || spec.contains('(') || !spec.contains('=') {
            let s = Spec::parse(spec)?;
            if s.engine != Self::ENGINE {
                return Err(format!(
                    "spec {spec:?} is for {:?}, not {:?}",
                    s.engine,
                    Self::ENGINE
                ));
            }
            Self::from_params(&s.params)
        } else {
            Self::from_params(&Spec::parse(&format!("{}:{spec}", Self::ENGINE))?.params)
        }
    }

    /// Full label `engine(k=v,...)`, accepted back by `parse`.
    fn label(&self) -> String {
        let vals = self.values();
        if vals.is_empty() {
            return Self::ENGINE.to_string();
        }
        let mut s = format!("{}(", Self::ENGINE);
        for (i, (k, v)) in vals.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let _ = write!(s, "{k}={v}");
        }
        s.push(')');
        s
    }
}

/// Declares a config struct with typed, documented, defaulted parameters.
///
/// ```ignore
/// engine_config! {
///     /// Doc comment.
///     pub struct MyConfig: "mine" {
///         /// Field doc.
///         temp: f32 = 0.3, "softmax temperature";
///     }
/// }
/// // A config that extends another one (all of the base's keys are accepted
/// // too and listed first):
/// engine_config! {
///     pub struct MyScoutConfig: "myscout" extends GreedyConfig {
///         info: f32 = 0.05, "weight of newly visible squares";
///     }
/// }
/// ```
#[macro_export]
macro_rules! engine_config {
    (
        $(#[$meta:meta])*
        pub struct $name:ident : $engine:literal {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $default:expr , $help:literal ; )*
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name { $( $(#[$fmeta])* pub $field: $ty, )* }

        impl Default for $name {
            fn default() -> Self { Self { $( $field: $default, )* } }
        }

        impl $crate::spec::ParamSet for $name {
            #[allow(unused_variables)]
            fn try_set(&mut self, key: &str, value: &str) -> Result<bool, String> {
                $( if key == stringify!($field) {
                    self.$field = value.parse::<$ty>().map_err(|e| {
                        format!("{}: bad value {:?} for {}: {}", $engine, value, key, e)
                    })?;
                    return Ok(true);
                } )*
                Ok(false)
            }
            fn values(&self) -> Vec<(&'static str, String)> {
                vec![ $( (stringify!($field), self.$field.to_string()), )* ]
            }
            fn help() -> Vec<$crate::spec::ParamHelp> {
                #[allow(unused_variables)]
                let d = Self::default();
                vec![ $( (stringify!($field), d.$field.to_string(), $help), )* ]
            }
        }

        impl $crate::spec::EngineConfig for $name {
            const ENGINE: &'static str = $engine;
        }
    };
    (
        $(#[$meta:meta])*
        pub struct $name:ident : $engine:literal extends $base:ty {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $default:expr , $help:literal ; )*
        }
    ) => {
        $(#[$meta])*
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name {
            /// The configuration this one extends.
            pub base: $base,
            $( $(#[$fmeta])* pub $field: $ty, )*
        }

        impl Default for $name {
            fn default() -> Self { Self { base: <$base>::default(), $( $field: $default, )* } }
        }

        impl $crate::spec::ParamSet for $name {
            fn try_set(&mut self, key: &str, value: &str) -> Result<bool, String> {
                $( if key == stringify!($field) {
                    self.$field = value.parse::<$ty>().map_err(|e| {
                        format!("{}: bad value {:?} for {}: {}", $engine, value, key, e)
                    })?;
                    return Ok(true);
                } )*
                $crate::spec::ParamSet::try_set(&mut self.base, key, value)
            }
            fn values(&self) -> Vec<(&'static str, String)> {
                let own: Vec<(&'static str, String)> =
                    vec![ $( (stringify!($field), self.$field.to_string()), )* ];
                [$crate::spec::ParamSet::values(&self.base), own].concat()
            }
            fn help() -> Vec<$crate::spec::ParamHelp> {
                #[allow(unused_variables)]
                let d = Self::default();
                let own: Vec<$crate::spec::ParamHelp> =
                    vec![ $( (stringify!($field), d.$field.to_string(), $help), )* ];
                [<$base as $crate::spec::ParamSet>::help(), own].concat()
            }
        }

        impl $crate::spec::EngineConfig for $name {
            const ENGINE: &'static str = $engine;
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    engine_config! {
        /// Test config.
        pub struct TestConfig: "test" {
            a: f32 = 0.5, "a";
            n: u32 = 3, "n";
        }
    }

    engine_config! {
        pub struct TestExt: "testext" extends TestConfig {
            b: f32 = 1.0, "b";
        }
    }

    #[test]
    fn spec_forms() {
        let s = Spec::parse("greedy").unwrap();
        assert_eq!(s.engine, "greedy");
        assert!(s.params.is_empty());
        let s = Spec::parse(" greedy:temp=0.3, risk = 2 ").unwrap();
        assert_eq!(
            s.params,
            vec![
                ("temp".to_string(), "0.3".to_string()),
                ("risk".to_string(), "2".to_string())
            ]
        );
        assert_eq!(Spec::parse("greedy(temp=0.3,risk=2)").unwrap(), s);
        assert!(Spec::parse("greedy(temp=0.3").is_err());
        assert!(Spec::parse("greedy:temp").is_err());
        assert!(Spec::parse("greedy:temp=1,temp=2").is_err());
        assert!(Spec::parse("").is_err());
        assert!(Spec::parse("gr eedy").is_err());
    }

    #[test]
    fn config_round_trip() {
        let c = TestConfig::parse("test:a=0.25").unwrap();
        assert_eq!(c, TestConfig { a: 0.25, n: 3 });
        assert_eq!(c.label(), "test(a=0.25,n=3)");
        assert_eq!(TestConfig::parse(&c.label()).unwrap(), c);
        assert_eq!(TestConfig::parse("n=7").unwrap().n, 7);
        assert!(TestConfig::parse("test:zzz=1").is_err());
        assert!(TestConfig::parse("test:n=1.5").is_err());
        assert!(TestConfig::parse("other:a=1").is_err());
        let e = TestExt::parse("testext:a=2,b=3").unwrap();
        assert_eq!(e.base.a, 2.0);
        assert_eq!(e.b, 3.0);
        assert_eq!(e.label(), "testext(a=2,n=3,b=3)");
        assert_eq!(TestExt::parse(&e.label()).unwrap(), e);
        assert_eq!(TestExt::help().len(), 3);
    }
}
