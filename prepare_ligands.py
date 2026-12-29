import os
import time
import requests
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

LIGANDS = [
    (1, "Triacetylchitotriose", "A", 123774),
    (2, "Vancomycin", "A", 14969),
    (3, "EGCG", "A", 65064),
    (4, "Theaflavin monogallate", "A", 169167),
    (5, "Delphinidin-3-glucoside (D3G)", "B", 443650),
    (6, "Malvidin-3-glucoside (M3G)", "B", 443652),
    (7, "Peonidin-3-glucoside (P3G)", "B", 443654),
    (8, "Cyanidin-3-glucoside (C3G)", "B", 441667),
    (9, "Cyanidin", "B", 128861),
    (10, "Myricetin-3-glucoside", "B", 5318606),
    (11, "Isoquercitrin", "B", 5280804),
    (12, "Rutin", "B", 5280805),
    (13, "Catechin", "B", 9064),
    (14, "Epicatechin", "B", 72276),
    (15, "Quercetin", "B", 5280343),
    (16, "Myricetin", "B", 5281672),
    (17, "Gallic acid", "B", 370),
    (18, "Syringic acid", "B", 10742),
    (19, "Caffeic acid", "B", 689043),
    (20, "Ferulic acid", "B", 445858),
    (21, "Phloroglucinaldehyde", "B", 68099),
    (22, "Riboflavin", "B", 493570),
    (23, "Cyanidin-3-p-coumaroylglucoside", "C", 44256744),
    (24, "Vitisin A", "C", 10325504),
    (25, "Luteolinidin", "C", 441701),
    (26, "Cyanidin-3-galactoside", "C", 441699),
    (27, "Cyanidin-3-arabinoside", "C", 12137509),
    (28, "Folic acid", "C", 135398658),
    (29, "D-Glucose", "D", 5793),
    (30, "Sucrose", "D", 5988),
    (31, "L-Lactic acid", "D", 107689),
]

OUTPUT_DIR = "ligands_3d"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def fetch_pubchem_data(cid):
    host = ".".join(["pubchem", "ncbi", "nlm", "nih", "gov"])
    path = f"/rest/pug/compound/cid/{cid}/property/"
    props_list = "IUPACName,Title,MolecularFormula,SMILES,IsomericSMILES,CanonicalSMILES,ConnectivitySMILES,InChIKey"
    url = f"https://{host}{path}{props_list}/JSON"
    resp = requests.get(url, timeout=15)
    resp.raise_for_status()
    props = resp.json()["PropertyTable"]["Properties"][0]
    smiles = (
        props.get("IsomericSMILES")
        or props.get("SMILES")
        or props.get("CanonicalSMILES")
        or props.get("ConnectivitySMILES")
    )
    if not smiles:
        raise ValueError(f"SMILES отсутствует в ответе PubChem: {props}")
    return {
        "PubChem_Title": props.get("Title", ""),
        "IUPAC_Name": props.get("IUPACName", ""),
        "Formula": props.get("MolecularFormula", ""),
        "InChIKey": props.get("InChIKey", ""),
        "Raw_SMILES": str(smiles),
    }

def calc_esol_logs(mol, clogp, mw, rotb):
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    heavy_atoms = mol.GetNumHeavyAtoms()
    ap = aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0.0
    return 0.16 - 0.63 * clogp - 0.0062 * mw + 0.066 * rotb - 0.74 * ap

def process_ligand(num, name, tier, cid):
    meta = fetch_pubchem_data(cid)
    mol = Chem.MolFromSmiles(meta["Raw_SMILES"])
    if mol is None:
        raise ValueError(f"Не удалось прочитать SMILES для CID {cid}: {meta['Raw_SMILES']}")

    chooser = rdMolStandardize.LargestFragmentChooser()
    clean_mol = chooser.choose(mol)
    clean_smiles = Chem.MolToSmiles(clean_mol, isomericSmiles=True)

    mw = round(Descriptors.MolWt(clean_mol), 2)
    clogp = round(Descriptors.MolLogP(clean_mol), 2)
    tpsa = round(rdMolDescriptors.CalcTPSA(clean_mol), 2)
    hbd = rdMolDescriptors.CalcNumHBD(clean_mol)
    hba = rdMolDescriptors.CalcNumHBA(clean_mol)
    charge = Chem.GetFormalCharge(clean_mol)
    rotb = rdMolDescriptors.CalcNumRotatableBonds(clean_mol)
    logs = round(calc_esol_logs(clean_mol, clogp, mw, rotb), 2)

    mol_h = Chem.AddHs(clean_mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    embed_status = AllChem.EmbedMolecule(mol_h, params)
    if embed_status == -1:
        params.useRandomCoords = True
        AllChem.EmbedMolecule(mol_h, params)

    opt_status = AllChem.MMFFOptimizeMolecule(mol_h, mmffVariant="MMFF94s", maxIters=3000)
    ff_used = "MMFF94s"
    if opt_status != 0:
        opt_status = AllChem.UFFOptimizeMolecule(mol_h, maxIters=3000)
        ff_used = "UFF"

    safe_name = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)
    sdf_path = os.path.join(OUTPUT_DIR, f"{num:02d}_{tier}_{safe_name}_CID{cid}.sdf")
    writer = Chem.SDWriter(sdf_path)
    mol_h.SetProp("_Name", f"{name} (CID:{cid})")
    mol_h.SetProp("Tier", tier)
    mol_h.SetProp("FormalCharge_PubChem", str(charge))
    writer.write(mol_h)
    writer.close()

    return {
        "No": num,
        "Name": name,
        "Tier": tier,
        "CID": cid,
        "PubChem_Title": meta["PubChem_Title"],
        "Formula": meta["Formula"],
        "InChIKey": meta["InChIKey"],
        "Clean_SMILES": clean_smiles,
        "MW": mw,
        "cLogP": clogp,
        "TPSA": tpsa,
        "HBD": hbd,
        "HBA": hba,
        "Q_base": charge,
        "RotB": rotb,
        "LogS_ESOL": logs,
        "ForceField": ff_used,
        "Converged": (opt_status == 0),
        "SDF_File": sdf_path,
    }

def main():
    records = []
    for num, name, tier, cid in LIGANDS:
        print(f"[{num:02d}/31] Обработка {name} (CID: {cid})...")
        try:
            rec = process_ligand(num, name, tier, cid)
            records.append(rec)
            print(f"  OK -> {rec['PubChem_Title']} | MW={rec['MW']} | Q={rec['Q_base']}")
        except Exception as e:
            print(f"  ОШИБКА для {name} (CID {cid}): {e}")
        time.sleep(0.25)

    df = pd.DataFrame(records)
    df.to_csv("ligands_descriptors.csv", index=False, encoding="utf-8-sig")
    df.to_excel("ligands_descriptors.xlsx", index=False)
    print(f"\nГотово! Успешно обработано: {len(records)} из 31.")
    print("Таблица сохранена в ligands_descriptors.csv и ligands_descriptors.xlsx")

if __name__ == "__main__":
    main()
