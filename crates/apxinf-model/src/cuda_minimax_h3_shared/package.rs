//! Reading one family's deployment manifest: the small file that names the checkpoints of a package directory so
//! `AutoModel` can recognise the directory without guessing from file names.
//!
//! The manifest's fields differ between the families (`video_vae` and `audio_vae` in the video-and-audio package, a
//! single `vae` in the image one), so each family deserialises its own field set. Reading the file, parsing it,
//! checking the schema, keeping every declared path inside the directory and naming the first missing part are shared.
use apxinf_core::{Error, Result};
use std::path::{Component, Path, PathBuf};

/// One family's manifest: file name, schema string and the family label used in messages.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Manifest {
    pub file: &'static str,
    pub schema: &'static str,
    pub label: &'static str,
}

impl Manifest {
    fn path(&self, dir: &Path) -> PathBuf {
        dir.join(self.file)
    }

    pub fn read(&self, dir: &Path) -> Result<String> {
        let path = self.path(dir);
        std::fs::read_to_string(&path)
            .map_err(|e| Error::Other(format!("read {}: {e}", path.display())))
    }

    /// Deserialise the text this manifest's file holds, naming the file in the error.
    pub fn parse<T: serde::de::DeserializeOwned>(&self, dir: &Path, text: &str) -> Result<T> {
        serde_json::from_str(text).map_err(|e| {
            let path = self.path(dir);
            Error::Other(format!("parse {}: {e}", path.display()))
        })
    }

    /// Reject a manifest whose declared `schema` is not this family's.
    pub fn check_schema(&self, dir: &Path, schema: &str) -> Result<()> {
        if schema != self.schema {
            let path = self.path(dir);
            return Err(Error::Other(format!(
                "{}: schema `{schema}` is not `{}`",
                path.display(),
                self.schema
            )));
        }
        Ok(())
    }

    /// Resolve one declared path, which must be relative and stay inside the package.
    pub fn inside(&self, dir: &Path, relative: &str, what: &str) -> Result<PathBuf> {
        let relative_path = Path::new(relative);
        if relative_path.is_absolute()
            || relative_path
                .components()
                .any(|c| matches!(c, Component::ParentDir))
        {
            return Err(Error::Other(format!(
                "{}: {what} `{relative}` must be a relative path inside the package",
                self.file
            )));
        }
        Ok(dir.join(relative_path))
    }

    /// Fail naming the first part the package is missing; `parts` are `(what, path, is_directory)` in manifest order.
    pub fn require(&self, parts: &[(&str, &Path, bool)]) -> Result<()> {
        for &(what, path, directory) in parts {
            let exists = if directory {
                path.is_dir()
            } else {
                path.is_file()
            };
            if !exists {
                return Err(Error::Other(format!(
                    "{} package is missing its {what}: {}",
                    self.label,
                    path.display()
                )));
            }
        }
        Ok(())
    }
}
