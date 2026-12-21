from app import ui


def test_decision_card_shows_label_and_threshold():
    assert "RET" in ui.decision_card(True, 0.42) and 'class="badge no"' in ui.decision_card(True, 0.42)
    assert "ONAY" in ui.decision_card(False, 0.42) and "0.42" in ui.decision_card(False, 0.42)


def test_text_is_escaped():
    assert "<script>" not in ui.section("<script>", "<b>") + ui.notice("<i>", "<script>")


def test_ablation_table_matches_paper_layout():
    import pandas as pd
    abl = pd.DataFrame({"model": ["rf"] * 4 + ["logreg"] * 4, "variant": ["baseline", "+if", "+km", "+both"] * 2,
                        "pr_auc": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]})
    t = ui.ablation_table(abl)
    assert list(t.columns) == ["Model", "Temel", "+IF", "+K-Means", "+İkisi"]
    assert list(t["Model"]) == ["RF", "LR"] and t.loc[1, "+İkisi"] == 0.8
