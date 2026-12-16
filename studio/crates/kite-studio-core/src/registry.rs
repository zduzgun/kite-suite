//! In-memory session registry for user-uploaded receptors (`.pdb`/`.cif`) and ligand libraries (`.sdf`/`.mol2`).

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;

use kite_proto::{
    ComplexSummary, LigandAtomPreview, LigandLibraryItem, ReceptorFormat, UploadLigandsResponse,
};
use serde::{Deserialize, Serialize};

use crate::formats::{ParsedLigand, ReceptorAuxData};
use crate::ParsedComplex;

/// Stored user-uploaded receptor in the active session.
#[derive(Debug, Clone)]
pub struct StoredReceptor {
    pub summary: ComplexSummary,
    pub complex: ParsedComplex,
    pub aux: ReceptorAuxData,
    pub format: ReceptorFormat,
    pub raw_text: String,
    pub is_user_uploaded: bool,
}

/// Stored small-molecule ligand in the session screening library.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredLigand {
    pub item: LigandLibraryItem,
    pub parsed: ParsedLigand,
}

/// Unified receptor bundle resolved from either `fixtures_dir` or `SessionRegistry`.
#[derive(Debug, Clone)]
pub struct LoadedReceptorBundle {
    pub complex: ParsedComplex,
    pub aux: ReceptorAuxData,
    pub raw_pdb_path: Option<PathBuf>,
    pub format: ReceptorFormat,
}

/// Session-scoped storage for uploaded receptors and screening ligands.
#[derive(Debug, Default)]
pub struct SessionRegistry {
    receptors: BTreeMap<String, StoredReceptor>,
    receptor_order: Vec<String>,
    ligands: BTreeMap<String, StoredLigand>,
    ligand_order: Vec<String>,
}

impl SessionRegistry {
    /// Creates an empty session registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Computes a collision-free receptor ID without colliding with built-in fixtures or existing uploads.
    pub fn allocate_unique_receptor_id(
        &self,
        desired: &str,
        reserved_fixture_ids: &BTreeSet<String>,
    ) -> String {
        let base = crate::formats::sanitize_identifier(desired, "RECEPTOR", 48).to_ascii_uppercase();
        if !reserved_fixture_ids.contains(&base) && !self.receptors.contains_key(&base) {
            return base;
        }
        let mut suffix = 2usize;
        loop {
            let candidate = format!("{base}_{suffix}");
            if !reserved_fixture_ids.contains(&candidate) && !self.receptors.contains_key(&candidate)
            {
                return candidate;
            }
            suffix += 1;
        }
    }

    /// Inserts or replaces a parsed uploaded receptor.
    pub fn insert_receptor(&mut self, stored: StoredReceptor) -> ComplexSummary {
        let key = stored.summary.id.to_ascii_uppercase();
        if !self.receptors.contains_key(&key) {
            self.receptor_order.push(key.clone());
        }
        let summary = stored.summary.clone();
        self.receptors.insert(key, stored);
        summary
    }

    /// Looks up a user-uploaded receptor by ID (case-insensitive).
    pub fn get_receptor(&self, id: &str) -> Option<&StoredReceptor> {
        self.receptors.get(&id.to_ascii_uppercase())
    }

    /// Lists uploaded receptor summaries in registration order.
    pub fn list_receptor_summaries(&self) -> Vec<ComplexSummary> {
        self.receptor_order
            .iter()
            .filter_map(|id| self.receptors.get(id).map(|r| r.summary.clone()))
            .collect()
    }

    /// Appends parsed ligands to the session library with unique `ligand_id`s.
    pub fn register_ligands(
        &mut self,
        source_file: &str,
        parsed_ligands: Vec<ParsedLigand>,
        skipped: Vec<String>,
    ) -> UploadLigandsResponse {
        let mut added = Vec::with_capacity(parsed_ligands.len());
        for lig in parsed_ligands {
            let ligand_id = self.allocate_unique_ligand_id(&lig.name);
            let atoms = lig
                .atoms
                .iter()
                .map(|a| LigandAtomPreview {
                    name: a.id.atom_name.clone(),
                    res_name: a.id.res_name.clone(),
                    elem: a.elem.clone(),
                })
                .collect();
            let bonds = lig.bonds.iter().map(|&(u, v)| [u, v]).collect();

            let item = LigandLibraryItem {
                ligand_id: ligand_id.clone(),
                name: lig.name.clone(),
                source_file: source_file.to_string(),
                format: lig.format,
                heavy_atom_count: lig.atoms.len(),
                total_atom_count: lig.total_atom_count,
                rotatable_bonds: lig.rotatable_bonds,
                molecular_weight: lig.molecular_weight,
                formula: lig.formula.clone(),
                has_3d_coords: lig.has_3d_coords,
                fnv1a_hex: lig.fnv1a_hex.clone(),
                properties: lig.properties.clone(),
                atoms,
                bonds,
            };
            self.ligand_order.push(ligand_id.clone());
            self.ligands.insert(
                ligand_id,
                StoredLigand {
                    item: item.clone(),
                    parsed: lig,
                },
            );
            added.push(item);
        }

        UploadLigandsResponse {
            added,
            skipped,
            total_library_count: self.ligands.len(),
        }
    }

    fn allocate_unique_ligand_id(&self, base_name: &str) -> String {
        let base = crate::formats::sanitize_identifier(base_name, "LIG", 48);
        if !self.ligands.contains_key(&base) {
            return base;
        }
        let mut idx = 2usize;
        loop {
            let candidate = format!("{base}_{idx}");
            if !self.ligands.contains_key(&candidate) {
                return candidate;
            }
            idx += 1;
        }
    }

    /// Lists all ligands in insertion order.
    pub fn list_ligands(&self) -> Vec<LigandLibraryItem> {
        self.ligand_order
            .iter()
            .filter_map(|id| self.ligands.get(id).map(|l| l.item.clone()))
            .collect()
    }

    /// Returns a stored ligand by `ligand_id`.
    pub fn get_ligand(&self, ligand_id: &str) -> Option<&StoredLigand> {
        self.ligands.get(ligand_id)
    }

    /// Removes a ligand by `ligand_id`.
    pub fn remove_ligand(&mut self, ligand_id: &str) -> bool {
        let removed = self.ligands.remove(ligand_id).is_some();
        if removed {
            self.ligand_order.retain(|id| id != ligand_id);
        }
        removed
    }

    /// Clears all ligands from the session library and returns the count removed.
    pub fn clear_ligands(&mut self) -> usize {
        let count = self.ligands.len();
        self.ligands.clear();
        self.ligand_order.clear();
        count
    }

    /// Exports ordered snapshots of all uploaded receptors and screening ligands for archiving.
    pub(crate) fn export_snapshot(&self) -> (Vec<StoredReceptor>, Vec<StoredLigand>) {
        let receptors = self
            .receptor_order
            .iter()
            .filter_map(|id| self.receptors.get(id).cloned())
            .collect();
        let ligands = self
            .ligand_order
            .iter()
            .filter_map(|id| self.ligands.get(id).cloned())
            .collect();
        (receptors, ligands)
    }

    /// Atomically replaces the uploaded receptor and ligand registry from a verified `.kiteproj` snapshot.
    pub(crate) fn replace_from_snapshot(
        &mut self,
        receptors: Vec<StoredReceptor>,
        ligands: Vec<StoredLigand>,
    ) {
        self.receptors.clear();
        self.receptor_order.clear();
        for rec in receptors {
            self.insert_receptor(rec);
        }

        self.ligands.clear();
        self.ligand_order.clear();
        for lig in ligands {
            let id = lig.item.ligand_id.clone();
            if !self.ligands.contains_key(&id) {
                self.ligand_order.push(id.clone());
            }
            self.ligands.insert(id, lig);
        }
    }
}
