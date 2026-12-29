cat << 'EOF' > prepare_receptors.py
import os
import requests
from rdkit import Chem
from rdkit.Chem import AllChem

os.makedirs("receptors_raw", exist_ok=True)
os.makedirs("receptors_clean", exist_ok=True)
os.makedirs("polymers_3d", exist_ok=True)

PDB_TARGETS = [
    ("7QEH", "S_SlpA1_L_amylovorus"),
    ("8ALU", "S_SlpA2_L_acidophilus"),
    ("8AOL", "S_SlpX_L_acidophilus"),
    ("1HEW", "Calib_Lysozyme"),
    ("1FVM", "Calib_Vancomycin_Complex"),
    ("4F5S", "Calib_BSA"),
    ("1I6Q", "Calib_Camel_Lactoferrin"),
]

def download_pdb(pdb_id, label):
    host = ".".join(["files", "rcsb", "org"])
    url = f"https://{host}/download/{pdb_id}.pdb"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    raw_path = f"receptors_raw/{pdb_id}_{label}.pdb"
    with open(raw_path, "w") as f:
        f.write(resp.text)

    clean_lines = []
    het_lines = []
    for line in resp.text.splitlines():
        if line.startswith("ATOM"):
            # Оставляем только цепь A для гомодимеров (например 4F5S), кроме 1FVM где цепь B может быть лигандом
            if pdb_id == "4F5S" and line[21] != "A":
                continue
            clean_lines.append(line)
        elif line.startswith("HETATM"):
            resname = line[17:20].strip()
            if resname in ("NAG", "DAL", "ALA", "LYS", "ACE") and pdb_id in ("1HEW", "1FVM"):
                het_lines.append(line)

    clean_path = f"receptors_clean/{pdb_id}_{label}_clean.pdb"
    with open(clean_path, "w") as f:
        f.write("\n".join(clean_lines) + "\nEND\n")

    if het_lines:
        lig_path = f"receptors_clean/{pdb_id}_ref_ligand.pdb"
        with open(lig_path, "w") as f:
            f.write("\n".join(het_lines) + "\nEND\n")

    print(f"OK: {pdb_id} ({label}) скачан и очищен.")

def download_alphafold(uniprot_id, label):
    host = ".".join(["alphafold", "ebi", "ac", "uk"])
    url = f"https://{host}/files/AF-{uniprot_id}-F1-model_v4.pdb"
    resp = requests.get(url, timeout=20)
    if resp.status_code != 200:
        url = f"https://{host}/files/AF-{uniprot_id}-F1-model_v6.pdb"
        resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    clean_path = f"receptors_clean/{uniprot_id}_{label}_clean.pdb"
    with open(clean_path, "w") as f:
        f.write(resp.text)
    print(f"OK: AlphaFold {uniprot_id} ({label}) скачан.")

# Полимерные фрагменты клеточной стенки (SMILES с корректной стереохимией и зарядами при pH 7.0)
POLYMERS = [
    (
        "PG1_mDAP",
        "CC(=O)N[C@@H]1[C@H](O)O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](C(=O)N[C@@H](C)C(=O)N[C@H](CCC(=O)N[C@@H](CCC[C@H](N)C(=O)[O-])C(=O)N[C@H](C)C(=O)[O-])C(N)=O)[C@H]2NC(C)=O)[C@@H]1O",
    ),
    (
        "PG2_LLys",
        "CC(=O)N[C@@H]1[C@H](O)O[C@H](CO)[C@@H](O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](C(=O)N[C@@H](C)C(=O)N[C@H](CCC(=O)N[C@@H](CCCCNC(=O)[C@H](N)CC(N)=O)C(=O)N[C@H](C)C(=O)[O-])C(N)=O)[C@H]2NC(C)=O)[C@@H]1O",
    ),
    (
        "TK1a_GroP_anionic",
        "COP(=O)([O-])OC[C@@H](O)COP(=O)([O-])OC[C@@H](O)COP(=O)([O-])OC[C@@H](O)COP(=O)([O-])OC[C@@H](O)COC",
    ),
    (
        "TK1b_GroP_dAla",
        "COP(=O)([O-])OC[C@@H](O)COP(=O)([O-])OC[C@@H](OC(=O)[C@H](C)[NH3+])COP(=O)([O-])OC[C@@H](O)COP(=O)([O-])OC[C@@H](OC(=O)[C@H](C)[NH3+])COC",
    ),
    (
        "TK2_RboP_anionic",
        "COP(=O)([O-])OC[C@H](O)[C@H](O)[C@H](O)COP(=O)([O-])OC[C@H](O)[C@H](O)[C@H](O)COP(=O)([O-])OC[C@H](O)[C@H](O)[C@H](O)COP(=O)([O-])OC[C@H](O)[C@H](O)[C@H](O)COC",
    ),
]

def build_polymers():
    for name, smi in POLYMERS:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            print(f"ОШИБКА SMILES для {name}")
            continue
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        if AllChem.EmbedMolecule(mol_h, params) == -1:
            params.useRandomCoords = True
            AllChem.EmbedMolecule(mol_h, params)
        if AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=5000) != 0:
            AllChem.UFFOptimizeMolecule(mol_h, maxIters=5000)

        sdf_path = f"polymers_3d/{name}.sdf"
        pdb_path = f"polymers_3d/{name}.pdb"
        Chem.SDWriter(sdf_path).write(mol_h)
        Chem.MolToPDBFile(mol_h, pdb_path)
        print(f"OK: Полимер {name} (заряд={Chem.GetFormalCharge(mol)}) сохранён в {pdb_path}")

if __name__ == "__main__":
    for pdb_id, label in PDB_TARGETS:
        download_pdb(pdb_id, label)
    download_alphafold("B3XKV5", "LPxTG_L_reuteri")
    build_polymers()
    print("\nВсе мишени клеточной стенки и калибровочные белки успешно подготовлены!")
EOF
python prepare_receptors.py
