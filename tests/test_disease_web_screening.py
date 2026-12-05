"""Disease workbench ranking and presentation with stubbed model outputs."""

from pathlib import Path

import pytest

from webapp.ops import design_disease


@pytest.fixture
def disease_run(monkeypatch, tmp_path):
    from webapp import design, state
    import af2_validator
    import misfolding_knowledge_base as kb

    pdb = tmp_path / "panel.pdb"
    pdb.write_text("".join(
        f"ATOM  {i:5d}  CA  ALA A{i:4d}    0.000  0.000  0.000\n"
        for i in range(1, 9)
    ))
    scaffold = {"chain": "A", "pdb_file": str(pdb), "sequence": "AAAAAAAA",
                "cdr_definitions": {"CDR": (1, 4)}}
    monkeypatch.setattr(kb, "get_scaffold", lambda key: scaffold)
    monkeypatch.setattr(kb, "get_known_epitope_regions", lambda key: [{"region": (1, 8)}])
    # Simulate a saved configuration with the old structure thresholds/weights.
    monkeypatch.setattr(state, "cascade_settings", lambda section: (
        {"iptm_min": .98, "plddt_min": .98, "ppl_max": 20},
        {"iptm": .99, "plddt": .99},
    ))
    validated = []

    def predict(sequences, **kwargs):
        validated.extend(sequences)
        return [{"success": True, "iptm": 0.2, "plddt": 62}] * len(sequences)

    monkeypatch.setattr(af2_validator, "validate_sequences", predict)

    def run(candidates, af2=True):
        def generate(*args, defer_cascade=False):
            assert defer_cascade
            return "samples", ">original\nACDE", candidates

        monkeypatch.setattr(design, "run_bfn_protein", generate)
        return design_disease({"sequence": scaffold["sequence"], "target_pdb": str(pdb),
                               "af2_validate": af2, "af2_topk": 1}, tmp_path)

    return run, validated


@pytest.mark.parametrize("af2", [False, True])
def test_bfn_confidence_is_display_only(disease_run, af2):
    run, validated = disease_run
    for low, high in [(0.0, 1.0), (1.0, 0.0)]:
        validated.clear()
        result = run([{"sequence": "DCFE", "ppl": 6, "iptm": high, "plddt": high},
                      {"sequence": "ACDE", "ppl": 2, "iptm": low, "plddt": low},
                      {"sequence": "FGHI", "ppl": 21, "iptm": 1, "plddt": 1}], af2)
        assert result.status == "ok"
        rows = [dict(zip(result.columns, row)) for row in result.rows]
        assert [r["Sequence"] for r in rows] == ["ACDE", "DCFE"]
        assert rows[0]["BFN ipTM"] == low and rows[1]["BFN pLDDT"] == high
        assert all(r["结合实测状态"] == "本次无实测记录" for r in rows)
        if af2:
            assert validated == ["ACDEAAAA"]
            assert [r["AF2 界面结构置信度"] for r in rows] == ["LOW", "-"]
        else:
            assert validated == []
            assert "AF2 界面结构置信度" not in result.columns


def test_no_sequence_passes_skips_af2_and_keeps_original_fasta(disease_run):
    run, validated = disease_run
    result = run([{"sequence": "ACDE", "ppl": 21, "iptm": 1.0}])
    assert result.status == "warn" and not result.rows
    assert not validated
    assert [Path(path).name for path in result.artifacts] == ["design.fasta"]
