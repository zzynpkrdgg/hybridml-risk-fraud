from app import ui


def test_decision_card_shows_label_and_threshold():
    assert "RET" in ui.decision_card(True, 0.42) and 'class="badge no"' in ui.decision_card(True, 0.42)
    assert "ONAY" in ui.decision_card(False, 0.42) and "0.42" in ui.decision_card(False, 0.42)


def test_text_is_escaped():
    assert "<script>" not in ui.section("<script>", "<b>") + ui.notice("<i>", "<script>")
