"""feature encoding correctness, dimension and rank."""

import itertools

import numpy as np
import pytest

from outcomeaware.models.features import FeatureEncoder, encoding_dimension

RES4 = (tuple("VGML"), tuple("DLGR"), tuple("GCLP"), tuple("VQAY"))
RES8 = (tuple("VGMLSRCQ"), tuple("DLGRIVKF"), tuple("GCLPVFDS"), tuple("VQAYTLSE"))


def all_sequences(residues):
    return np.array(["".join(p) for p in itertools.product(*residues)])


def test_dimension_matches_the_specified_formula():
    enc = FeatureEncoder(RES8, order=2)
    assert enc.dimension == 1 + 4 * 7 + 6 * 7**2 == 323
    assert encoding_dimension(4, 8, 2) == 323
    assert FeatureEncoder(RES8, order=1).dimension == 1 + 4 * 7 == 29


def test_full_rank_on_the_complete_design():
    """Reference coding must be identifiable; full one-hot would not be."""
    for residues in (RES4, RES8):
        seqs = all_sequences(residues)
        for order in (1, 2):
            enc = FeatureEncoder(residues, order=order)
            phi = enc.transform(seqs)
            assert phi.shape == (seqs.size, enc.dimension)
            assert np.linalg.matrix_rank(phi) == enc.dimension


def test_reference_genotype_has_only_the_intercept():
    enc = FeatureEncoder(RES8, order=2)
    ref = enc.reference_genotype
    assert ref == "VDGV"
    phi = enc.transform(np.array([ref]))
    assert phi[0, 0] == 1.0
    assert phi[0, 1:].sum() == 0.0


def test_single_mutant_activates_exactly_one_main_effect():
    enc = FeatureEncoder(RES8, order=2)
    phi = enc.transform(np.array(["GDGV"]))  # position 0 changed from V to G
    blocks = enc.block_slices()
    assert phi[0, blocks["main"]].sum() == 1.0
    assert phi[0, blocks["pairwise"]].sum() == 0.0


def test_double_mutant_activates_one_pairwise_term():
    enc = FeatureEncoder(RES8, order=2)
    phi = enc.transform(np.array(["GLGV"]))  # positions 0 and 1 changed
    blocks = enc.block_slices()
    assert phi[0, blocks["main"]].sum() == 2.0
    assert phi[0, blocks["pairwise"]].sum() == 1.0


def test_quadruple_mutant_activates_all_six_pairs():
    enc = FeatureEncoder(RES8, order=2)
    phi = enc.transform(np.array(["GLCQ"]))
    blocks = enc.block_slices()
    assert phi[0, blocks["main"]].sum() == 4.0
    assert phi[0, blocks["pairwise"]].sum() == 6.0


def test_features_are_binary_and_names_align():
    enc = FeatureEncoder(RES8, order=2)
    seqs = all_sequences(RES8)[:200]
    phi = enc.transform(seqs)
    assert set(np.unique(phi)) <= {0.0, 1.0}
    assert len(enc.feature_names()) == enc.dimension


def test_rejects_residue_outside_alphabet():
    enc = FeatureEncoder(RES8, order=2)
    with pytest.raises(ValueError, match="outside this encoder's alphabet"):
        enc.transform(np.array(["WWWW"]))


def test_pairwise_model_can_express_any_additive_function():
    """Sanity check that the encoding spans what it claims to."""
    rng = np.random.default_rng(0)
    seqs = all_sequences(RES4)
    enc1 = FeatureEncoder(RES4, order=1)
    enc2 = FeatureEncoder(RES4, order=2)
    theta1 = rng.normal(size=enc1.dimension)
    y = enc1.transform(seqs) @ theta1
    phi2 = enc2.transform(seqs)
    coef, *_ = np.linalg.lstsq(phi2, y, rcond=None)
    assert np.allclose(phi2 @ coef, y, atol=1e-8)
