use std::cell::OnceCell;

use anyhow::Result;

use crate::inference::tensor::AtenTensor;

#[derive(Default)]
pub struct Residency(OnceCell<AtenTensor>);

impl From<AtenTensor> for Residency {
    fn from(value: AtenTensor) -> Self {
        Self(OnceCell::from(value))
    }
}

impl Residency {
    pub fn aliases(&self, value: &AtenTensor) -> Result<bool> {
        match self.0.get() {
            Some(source) => source.aliases(value),
            None => Ok(false),
        }
    }

    pub fn get_or_load(&self, load: impl FnOnce() -> Result<AtenTensor>) -> Result<AtenTensor> {
        if let Some(value) = self.0.get() {
            return value.retain();
        }
        let value = load()?;
        self.0.get_or_init(|| value).retain()
    }
}

#[cfg(test)]
impl Residency {
    pub fn is_loaded(&self) -> bool {
        self.0.get().is_some()
    }
}
