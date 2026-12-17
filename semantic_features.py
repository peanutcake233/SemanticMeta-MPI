import numpy as np
from rdkit import Chem

NUM_ATOM_FEAT = 34


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f"input {x} not in allowable set {allowable_set}")
    return [x == s for s in allowable_set]

def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]

def atom_features(atom, explicit_H=False, use_chirality=True):
    symbol = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "other"]
    degree = [0, 1, 2, 3, 4, 5, 6]
    hybridization_type = [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
        "other",
    ]
    results = (
        one_of_k_encoding_unk(atom.GetSymbol(), symbol)
        + one_of_k_encoding(atom.GetDegree(), degree)
        + [atom.GetFormalCharge(), atom.GetNumRadicalElectrons()]
        + one_of_k_encoding_unk(atom.GetHybridization(), hybridization_type)
        + [atom.GetIsAromatic()]
    )
    if not explicit_H:
        results += one_of_k_encoding_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
    if use_chirality:
        try:
            results += one_of_k_encoding_unk(atom.GetProp("_CIPCode"), ["R", "S"]) + [
                atom.HasProp("_ChiralityPossible")
            ]
        except Exception:
            results += [False, False] + [atom.HasProp("_ChiralityPossible")]
    return results

def adjacent_matrix(mol):
    return np.array(Chem.GetAdjacencyMatrix(mol), dtype=np.float32)

def mol_features(smiles):
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None, None
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except Exception:
            pass
    except Exception:
        return None, None
    atom_feat = np.zeros((mol.GetNumAtoms(), NUM_ATOM_FEAT), dtype=np.float32)
    for atom in mol.GetAtoms():
        atom_feat[atom.GetIdx(), :] = atom_features(atom)
    return atom_feat, adjacent_matrix(mol)

def seq_to_kmers(seq, k=3):
    seq = seq.strip()
    if len(seq) < k:
        return []
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]

def get_protein_embedding(model, protein_kmers):
    vec = np.zeros((len(protein_kmers), 100), dtype=np.float32)
    for i, word in enumerate(protein_kmers):
        vec[i, :] = model.wv[word]
    return vec
