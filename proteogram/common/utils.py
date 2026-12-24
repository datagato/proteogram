from .constants import RESIDUE_LIST, UNKNOWN_RESIDUE
import glob
import io
import pickle
import yaml
import os

from Bio import PDB


PARSER = PDB.PDBParser(PERMISSIVE=1)

# Proteogram image formats accepted on input. png is create_v2_proteograms.py's
# default and what the per-channel ablation sets are written in, since JPEG
# chroma subsampling erases much of the difference between channels. jpg is
# still accepted so datasets generated before the switch keep working.
PROTEOGRAM_IMAGE_EXTENSIONS = ('.png', '.jpg')


def find_proteogram_images(directory, recursive=False):
    """Return a sorted list of proteogram image paths under directory.

    Accepts both .png and .jpg so datasets generated before png became the
    default are still consumed by the same training, similarity and
    corpus-embedding scripts.

    Extensions are matched case-insensitively. Globbing a wildcard pattern is
    case-sensitive even where the filesystem is not (os.path.normcase is a
    no-op on posix), so a dataset written as .PNG would otherwise be visible
    to some callers and invisible to others. Matching on the lowercased
    extension instead keeps every caller agreeing, and cannot double-count a
    file the way globbing each case variant separately could.

    Args:
        directory: Directory to search.
        recursive: If True, descend into subdirectories. Corpora are often
            laid out in per-class subfolders; training and similarity read a
            single flat directory, so this defaults to False.

    Returns:
        Sorted list of paths. Empty if directory holds no proteogram images.
    """
    pattern = os.path.join(directory, '**', '*') if recursive \
        else os.path.join(directory, '*')
    return sorted(
        path
        for path in glob.glob(pattern, recursive=recursive)
        if os.path.splitext(path)[1].lower() in PROTEOGRAM_IMAGE_EXTENSIONS
        and os.path.isfile(path)
    )

def index_proteogram_images(directory):
    """Map lower-cased proteogram ID (filename stem) to its image path.

    Built once so callers resolving many IDs do not rescan the directory per
    lookup. Accepts the same formats as find_proteogram_images; if an ID
    exists in more than one, the format listed first in
    PROTEOGRAM_IMAGE_EXTENSIONS (png, lossless) wins.

    Args:
        directory: Directory to search (not recursive).

    Returns:
        Dict {stem.lower(): path}.
    """
    rank = {ext: i for i, ext in enumerate(PROTEOGRAM_IMAGE_EXTENSIONS)}
    index, best = {}, {}
    for path in find_proteogram_images(directory):
        stem, ext = os.path.splitext(os.path.basename(path))
        key, r = stem.lower(), rank[ext.lower()]
        if r < best.get(key, len(rank)):
            index[key], best[key] = path, r
    return index

class _DeviceUnpickler(pickle.Unpickler):
    """Unpickle torch tensors onto map_location.

    Corpus embeddings are written with plain pickle.dump, so each tensor's
    storage is serialised via torch.storage._load_from_bytes, which restores
    it on the device it was saved from. Embeddings made on a GPU therefore
    fail to load on a machine without CUDA. Routing that call through
    torch.load with map_location fixes the device.
    """

    def __init__(self, file, map_location):
        super().__init__(file)
        self._map_location = map_location

    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            import torch
            return lambda b: torch.load(io.BytesIO(b),
                                        map_location=self._map_location,
                                        weights_only=False)
        return super().find_class(module, name)


def load_embeddings(path, map_location='cpu'):
    """Load a pickled corpus-embeddings dict onto map_location.

    Works for embeddings saved on any device (e.g. made on a GPU, loaded on
    a CPU-only machine). Like any pickle, only load files you trust.

    Args:
        path: Pickle written by measure_similarity_v2.py --embed or
            create_corpus_embeddings.py.
        map_location: Device for the tensors, as for torch.load.
    """
    with open(path, 'rb') as fh:
        return _DeviceUnpickler(fh, map_location).load()

def get_3letter_res_name(res_code):
    lookup = dict(RESIDUE_LIST)
    return lookup.get(res_code, UNKNOWN_RESIDUE[1])

def read_yaml(file_path):
    with open(file_path, "r") as f:
        return yaml.safe_load(f)
    
def split_by_chain_and_save(pdb_file, chain_id, scope_sid,  scope_pdbs_dir):
    """
    Parse the single PDB file downloaded with biopython into it's chains and
    save with the scope sid name in the scope_pdbs_dir
    """
    structure = PARSER.get_structure(pdb_file, pdb_file)
    writer = PDB.PDBIO()
    filename = os.path.join(scope_pdbs_dir, f'{scope_sid}.ent')
    writer.set_structure(structure)
    writer.save(filename, ChainSelect(chain_id))

class ChainSelect(PDB.Select):
    def __init__(self, chain):
        self.chain = chain

    def accept_chain(self, chain):
        if chain.get_id() == self.chain:
            return 1
        else:
            return 0