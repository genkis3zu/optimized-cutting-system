"""
Placement invariants for the batch optimizer.

Whatever the input, a result must place each requested panel exactly once or
report it as unplaced, keep every panel inside its sheet, and never overlap
two panels (leaving at least the kerf between them).
"""

import random
import threading
from collections import Counter

import pytest

from core.batch_optimizer import MaterialBatchOptimizer, SimpleMathCalculator
from models.batch_models import MaterialBatch
from models.core_models import OptimizationType, Panel, SteelSheet
from processing.phase1_individual import IndividualMaterialProcessor

TOLERANCE = 1e-6


def panel(panel_id, width, height, quantity=1, material="SGCC", thickness=6.0, **kwargs):
    return Panel(panel_id, width, height, quantity, material, thickness, **kwargs)


def optimize(panels, kerf=0.0, sheet=None):
    first = panels[0]
    batch = MaterialBatch(first.material, first.thickness, panels, sheet or SteelSheet())
    return MaterialBatchOptimizer().optimize_batch(batch, kerf)


def gap(a, b):
    """Clearance between two placed panels (negative when they overlap)."""
    horizontal = max(b.x - (a.x + a.actual_width), a.x - (b.x + b.actual_width))
    vertical = max(b.y - (a.y + a.actual_height), a.y - (b.y + b.actual_height))
    return max(horizontal, vertical)


def assert_valid(result, panels, kerf=0.0):
    placed = [pp for sheet in result.placement_results for pp in sheet.panels]

    # Every requested piece is accounted for exactly once
    requested = Counter()
    for p in panels:
        requested[(p.cutting_width, p.cutting_height)] += p.quantity
    accounted = Counter((pp.panel.cutting_width, pp.panel.cutting_height) for pp in placed)
    for p in result.unplaced_panels:
        accounted[(p.cutting_width, p.cutting_height)] += p.quantity
    assert accounted == requested
    assert len({id(pp.panel) for pp in placed}) == len(placed)

    for sheet_result in result.placement_results:
        sheet = sheet_result.sheet
        assert sheet_result.panels, "a used sheet must hold at least one panel"
        for pp in sheet_result.panels:
            assert pp.x >= -TOLERANCE and pp.y >= -TOLERANCE
            assert pp.x + pp.actual_width <= sheet.width + TOLERANCE
            assert pp.y + pp.actual_height <= sheet.height + TOLERANCE
            assert pp.panel.allow_rotation or not pp.rotated
        for i, a in enumerate(sheet_result.panels):
            for b in sheet_result.panels[i + 1:]:
                assert gap(a, b) >= kerf - TOLERANCE, f"{a.panel.id} and {b.panel.id} too close"


def placed_count(result):
    return sum(len(sheet.panels) for sheet in result.placement_results)


class TestSingleSize:
    def test_968x712_stacks_four_per_sheet(self):
        panels = [panel("demo", 968, 712, 12)]
        result = optimize(panels)
        assert_valid(result, panels)
        assert [len(s.panels) for s in result.placement_results] == [4, 4, 4]
        assert result.unplaced_panels == []

    def test_separate_rows_of_the_same_size_are_optimized_together(self):
        """Two orders for the same size used to fail the whole material group."""
        panels = [panel("order1", 968, 712, 4), panel("order2", 968, 712, 4)]
        result = optimize(panels)
        assert_valid(result, panels)
        assert placed_count(result) == 8
        assert len(result.placement_results) == 2

    def test_panel_ids_are_unique_across_sheets(self):
        panels = [panel("demo", 968, 712, 12)]
        result = optimize(panels)
        ids = [pp.panel.id for s in result.placement_results for pp in s.panels]
        assert len(set(ids)) == 12

    def test_kerf_is_left_between_panels(self):
        panels = [panel("k", 750, 775, 8)]
        assert [len(s.panels) for s in optimize(panels, kerf=0.0).placement_results] == [8]
        with_kerf = optimize(panels, kerf=3.0)
        assert_valid(with_kerf, panels, kerf=3.0)
        assert [len(s.panels) for s in with_kerf.placement_results] == [3, 3, 2]

    def test_panel_taller_than_sheet_terminates_and_is_reported_unplaced(self):
        """Expanded height above the sheet height used to loop forever."""
        panels = [panel("tall", 500, 3000, 2, allow_rotation=False,
                        expanded_width=500, expanded_height=3150)]
        outcome = {}
        worker = threading.Thread(target=lambda: outcome.update(result=optimize(panels)), daemon=True)
        worker.start()
        worker.join(timeout=10)
        assert not worker.is_alive(), "optimizer did not terminate"
        result = outcome["result"]
        assert result.placement_results == []
        assert sum(p.quantity for p in result.unplaced_panels) == 2

    def test_panel_wider_than_sheet_is_rotated_when_allowed(self):
        sheet = SteelSheet(width=1000, height=3000)
        panels = [panel("wide", 1400, 600, 3)]
        result = optimize(panels, sheet=sheet)
        assert_valid(result, panels)
        assert placed_count(result) == 3
        assert all(pp.rotated for s in result.placement_results for pp in s.panels)

    def test_panel_wider_than_sheet_is_unplaced_when_rotation_is_not_allowed(self):
        sheet = SteelSheet(width=1000, height=3000)
        panels = [panel("wide", 1400, 600, 3, allow_rotation=False)]
        result = optimize(panels, sheet=sheet)
        assert_valid(result, panels)
        assert placed_count(result) == 0

    def test_slightly_oversized_panel_does_not_overhang_the_sheet(self):
        panels = [panel("over", 1500, 700, 2, allow_rotation=False,
                        expanded_width=1500.5, expanded_height=700)]
        result = optimize(panels)
        assert_valid(result, panels)
        assert placed_count(result) == 0

    def test_single_sheet_helper_keeps_quantity_limit(self):
        result = SimpleMathCalculator().calculate_single_size_placement(
            panel("p", 968, 712, 3), SteelSheet(), kerf_width=0.0)
        assert len(result.panels) == 3


class TestMixedSizes:
    def test_duplicate_ids_do_not_lose_panels(self):
        """Panels sharing an id used to vanish once one of them was placed."""
        panels = [panel("P1", 1400, 1500, 3), panel("P1", 1300, 1400, 3)]
        result = optimize(panels)
        assert_valid(result, panels)
        assert placed_count(result) == 6

    def test_unplaceable_panel_is_reported_and_others_are_placed(self):
        panels = [panel("ok", 600, 900, 3, allow_rotation=False),
                  panel("too_big", 1400, 3000, 1, allow_rotation=False,
                        expanded_width=1600, expanded_height=3000)]
        result = optimize(panels, kerf=3.0)
        assert_valid(result, panels, kerf=3.0)
        assert placed_count(result) == 3
        assert [p.id for p in result.unplaced_panels] == ["too_big"]

    def test_unplaceable_panel_does_not_shift_the_layout(self):
        """A panel that fits nowhere must not push the first row off the sheet edge."""
        panels = [panel("too_big", 1400, 3000, 1, allow_rotation=False,
                        expanded_width=1600, expanded_height=3000),
                  panel("ok", 600, 900, 1, allow_rotation=False)]
        result = optimize(panels, kerf=3.0)
        first = result.placement_results[0].panels[0]
        assert (first.x, first.y) == (0.0, 0.0)

    @pytest.mark.parametrize("seed", range(20))
    @pytest.mark.parametrize("kerf", [0.0, 3.0])
    def test_random_batches_keep_the_invariants(self, seed, kerf):
        rng = random.Random(seed)
        panels = [
            panel(f"p{i}",
                  rng.choice([120, 300, 450, 600, 750, 900, 1200, 1500]),
                  rng.choice([80, 300, 500, 800, 1100, 1600, 3100]),
                  rng.randint(1, 6),
                  allow_rotation=rng.random() < 0.7)
            for i in range(rng.randint(2, 15))
        ]
        result = optimize(panels, kerf=kerf)
        assert_valid(result, panels, kerf=kerf)
        assert result.unplaced_panels == []


class TestMaterialGrouping:
    def test_materials_are_never_mixed_on_a_sheet(self):
        panels = [panel("a", 600, 900, 5, material="SGCC"),
                  panel("b", 600, 900, 5, material="SPCC", thickness=4.5),
                  panel("c", 500, 400, 5, material="SGCC")]
        result = IndividualMaterialProcessor().process_all_materials(panels, kerf_width=0.0)
        assert len(result.processing_results) == 2
        for batch_result in result.processing_results:
            for sheet in batch_result.placement_results:
                assert {pp.panel.material for pp in sheet.panels} == {batch_result.batch.material_type}
        assert sum(placed_count(r) for r in result.processing_results) == 15

    def test_same_size_batch_is_classified_as_simple_math(self):
        batch = MaterialBatch("SGCC", 6.0, [panel("a", 968, 712, 2), panel("b", 968, 712, 2)])
        assert batch.determine_optimization_type() == OptimizationType.SIMPLE_MATH
