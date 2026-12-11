//! Core of MLEQ (machine-learned EQ): DSP, the staged search driven by blind A/B preferences (a
//! Gaussian-process preference model choosing each next comparison), and exporters for
//! common parametric EQ formats.

pub mod curve;
pub mod dsp;
pub mod export;
pub mod genome;
pub mod gp;
pub mod import;
pub mod rng;
pub mod search;
