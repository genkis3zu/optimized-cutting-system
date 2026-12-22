"""End-to-end checks of the input → PI expansion → optimization workflow."""

import pytest

from processing.dimension_processor import DimensionInput
from processing.integrated_processor import IntegratedProcessor


def item(panel_id, width, height, quantity=1, pi_code="", material="SGCC", thickness=6.0):
    return DimensionInput(panel_id, pi_code, width, height, quantity, material, thickness)


def placed_ids(result):
    return [pp.panel.id
            for batch in result.individual_optimization_result.processing_results
            for sheet in batch.placement_results
            for pp in sheet.panels]


def test_invalid_row_is_reported_without_aborting_the_run():
    processor = IntegratedProcessor()
    result = processor.process_complete_workflow([
        item("ok", 500, 500, 2),
        item("too_wide", 1600, 1600),
        item("no_quantity", 500, 500, quantity=0),
    ])
    assert len(placed_ids(result)) == 2
    assert result.input_summary["total_input_items"] == 3
    assert result.input_summary["valid_panels"] == 1
    assert result.input_summary["errors"] == 2
    rejected = {r.input_data.panel_id for r in processor.dimension_processor.rejected_inputs}
    assert rejected == {"too_wide", "no_quantity"}


def test_only_invalid_rows_gives_an_empty_result():
    result = IntegratedProcessor().process_complete_workflow([item("too_wide", 1600, 1600)])
    assert result.total_sheets_used == 0
    assert result.input_summary["errors"] == 1


@pytest.mark.parametrize("quantity", [3, 10])
def test_every_panel_is_placed_exactly_once(quantity):
    """Low-efficiency sheets used to be handed to a second pass and reported again."""
    result = IntegratedProcessor().process_complete_workflow([item("A", 968, 712, quantity)])
    assert len(placed_ids(result)) == quantity
    assert len(set(placed_ids(result))) == quantity
    assert result.total_sheets_used == -(-quantity // 4)
    assert result.residual_optimization_result is None
    for batch in result.individual_optimization_result.processing_results:
        assert batch.unplaced_panels == []


def test_mixed_sizes_are_counted_once():
    result = IntegratedProcessor().process_complete_workflow(
        [item("A", 900, 700, 2), item("B", 800, 650, 1)])
    assert len(placed_ids(result)) == 3
    assert result.total_sheets_used == 1


def test_kerf_setting_reaches_the_optimizer():
    panels = [item("K", 750, 775, 8)]
    assert IntegratedProcessor().process_complete_workflow(panels).total_sheets_used == 1
    # With a 3mm kerf only 3 rows of 775 fit unrotated; turning a fourth panel gives 4 per sheet
    assert IntegratedProcessor(kerf_width=3.0).process_complete_workflow(panels).total_sheets_used == 2


def test_pi_code_expansion_is_applied_to_cutting_size():
    result = IntegratedProcessor().process_complete_workflow(
        [item("lux", 1192, 571, 2, pi_code="77131000", material="KW90", thickness=0.5)])
    placed = [pp for batch in result.individual_optimization_result.processing_results
              for sheet in batch.placement_results for pp in sheet.panels]
    assert {(pp.panel.cutting_width, pp.panel.cutting_height) for pp in placed} == {(1268.0, 612.0)}
