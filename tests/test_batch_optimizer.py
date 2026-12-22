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

from core.batch_optimizer import (
    ALGORITHM_AUTO, ALGORITHM_GRID, ALGORITHM_SHELF, ALGORITHMS,
    SHEET_SELECTION_FEWEST, SHEET_SELECTION_YIELD,
    MaterialBatchOptimizer, SimpleMathCalculator,
)
from models.batch_models import MaterialBatch
from models.core_models import OptimizationType, Panel, SteelSheet
from processing.phase1_individual import IndividualMaterialProcessor, matching_stock_sheets

TOLERANCE = 1e-6


def panel(panel_id, width, height, quantity=1, material="SGCC", thickness=6.0, **kwargs):
    return Panel(panel_id, width, height, quantity, material, thickness, **kwargs)


def optimize(panels, kerf=0.0, sheet=None, algorithm=ALGORITHM_AUTO, candidates=None,
             sheet_selection=SHEET_SELECTION_YIELD, reuse_offcuts=True):
    first = panels[0]
    batch = MaterialBatch(first.material, first.thickness, panels, sheet or SteelSheet(),
                          sheet_candidates=candidates or [])
    return MaterialBatchOptimizer().optimize_batch(batch, kerf, algorithm, sheet_selection, reuse_offcuts)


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

        # Offcuts are free space: inside the sheet, clear of every panel and of each other
        offcuts = [Offcut(*offcut) for offcut in sheet_result.offcuts]
        for i, offcut in enumerate(offcuts):
            assert offcut.x >= -TOLERANCE and offcut.y >= -TOLERANCE
            assert offcut.x + offcut.actual_width <= sheet.width + TOLERANCE
            assert offcut.y + offcut.actual_height <= sheet.height + TOLERANCE
            assert min(offcut.actual_width, offcut.actual_height) >= 50 - TOLERANCE
            for pp in sheet_result.panels:
                assert gap(offcut, pp) >= kerf - TOLERANCE, f"offcut {offcut} overlaps {pp.panel.id}"
            for other in offcuts[i + 1:]:
                assert gap(offcut, other) >= -TOLERANCE, f"offcuts {offcut} and {other} overlap"


class Offcut:
    """Leftover rectangle with the attribute names gap() expects"""

    def __init__(self, x, y, width, height):
        self.x, self.y, self.actual_width, self.actual_height = x, y, width, height

    def __repr__(self):
        return f"({self.x:g},{self.y:g} {self.actual_width:g}x{self.actual_height:g})"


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
        with_kerf = optimize(panels, kerf=3.0, algorithm=ALGORITHM_GRID, reuse_offcuts=False)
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


def stock(width, height, code=""):
    return SteelSheet(width=width, height=height, thickness=0.5, material="KW90",
                      material_code=code, name=f"KW90 0.5X{width}X{height}")


# Part of the registered KW90 0.5mm sheets in data/materials.db
KW90_STOCK = [stock(w, h) for w, h in [
    (868, 2062), (968, 612), (968, 2062), (968, 2456), (968, 2856), (968, 3030),
    (1068, 2062), (1068, 2456), (1268, 2062), (1268, 2456),
]]


def kw90(panel_id, width, height, quantity):
    return panel(panel_id, width, height, quantity, material="KW90", thickness=0.5)


def used_sheets(result):
    return Counter(s.sheet.name for s in result.placement_results)


class TestAlgorithmChoice:
    def test_unknown_algorithm_is_rejected(self):
        with pytest.raises(ValueError):
            optimize([panel("a", 500, 500)], algorithm="best")

    @pytest.mark.parametrize("algorithm", ALGORITHMS)
    def test_every_algorithm_keeps_the_invariants(self, algorithm):
        panels = [panel("a", 900, 700, 5), panel("b", 600, 400, 7), panel("c", 300, 1200, 3)]
        result = optimize(panels, kerf=3.0, algorithm=algorithm)
        assert_valid(result, panels, kerf=3.0)
        assert result.unplaced_panels == []

    def test_grid_keeps_one_size_per_sheet(self):
        panels = [panel("a", 900, 700, 5), panel("b", 600, 400, 7)]
        result = optimize(panels, algorithm=ALGORITHM_GRID, reuse_offcuts=False)
        for sheet in result.placement_results:
            assert len({(pp.panel.cutting_width, pp.panel.cutting_height) for pp in sheet.panels}) == 1

    def test_shelf_mixes_sizes_on_a_sheet(self):
        panels = [panel("a", 900, 700, 2), panel("b", 600, 400, 2)]
        result = optimize(panels, algorithm=ALGORITHM_SHELF)
        assert len(result.placement_results) == 1
        assert result.algorithm_used == "ComplexAlgorithm_FirstFit"

    def test_auto_is_never_worse_than_either_algorithm(self):
        panels = [panel("a", 900, 700, 5), panel("b", 600, 400, 7), panel("c", 750, 775, 8)]

        def score(result):
            return (len(result.unplaced_panels), -round(result.efficiency, 6), len(result.placement_results))

        auto = score(optimize(panels, kerf=3.0, algorithm=ALGORITHM_AUTO))
        assert auto == min(score(optimize(panels, kerf=3.0, algorithm=a)) for a in (ALGORITHM_GRID, ALGORITHM_SHELF))

    def test_auto_keeps_the_grid_when_results_are_equal(self):
        assert optimize([panel("demo", 968, 712, 12)]).algorithm_used == "SimpleMath"


class TestStockSheetSelection:
    def test_exact_size_stock_is_used_for_matching_panels(self):
        """18 panels of 968x612: the production sample uses 18 sheets of 968x612 (100%)."""
        panels = [kw90("lux", 968, 612, 18)]
        result = optimize(panels, candidates=KW90_STOCK)
        assert_valid(result, panels)
        assert used_sheets(result) == {"KW90 0.5X968X612": 18}
        assert result.efficiency == pytest.approx(1.0)

    def test_sheet_width_and_length_follow_the_panel(self):
        """4 panels of 1056x612: the production sample uses one 1068x2456 sheet (99%)."""
        panels = [kw90("lux", 1056, 612, 4)]
        result = optimize(panels, candidates=KW90_STOCK)
        assert used_sheets(result) == {"KW90 0.5X1068X2456": 1}

    def test_fewest_sheets_prefers_long_sheets(self):
        panels = [kw90("lux", 968, 612, 18)]
        result = optimize(panels, candidates=KW90_STOCK, sheet_selection=SHEET_SELECTION_FEWEST)
        assert_valid(result, panels)
        assert len(result.placement_results) == 5   # 4 per 968x2456 or longer sheet
        assert "KW90 0.5X968X612" not in used_sheets(result)

    def test_only_the_given_candidates_are_used(self):
        """Narrowing the candidates (材料の選定) changes which sheet is cut."""
        panels = [kw90("lux", 968, 612, 6)]
        only_long = [s for s in KW90_STOCK if s.height >= 2062]
        result = optimize(panels, candidates=only_long)
        assert set(used_sheets(result)) <= {s.name for s in only_long}
        assert "KW90 0.5X968X612" not in used_sheets(result)

    def test_panel_that_fits_no_candidate_is_unplaced(self):
        panels = [kw90("wide", 1400, 1400, 1)]
        result = optimize(panels, candidates=KW90_STOCK)
        assert result.placement_results == []
        assert len(result.unplaced_panels) == 1

    def test_template_is_used_without_candidates(self):
        result = optimize([kw90("a", 968, 612, 2)])
        assert {(s.sheet.width, s.sheet.height) for s in result.placement_results} == {(1500.0, 3100.0)}

    @pytest.mark.parametrize("seed", range(10))
    @pytest.mark.parametrize("algorithm", ALGORITHMS)
    @pytest.mark.parametrize("sheet_selection", [SHEET_SELECTION_YIELD, SHEET_SELECTION_FEWEST])
    @pytest.mark.parametrize("reuse_offcuts", [True, False])
    def test_random_batches_on_stock_sheets_keep_the_invariants(self, seed, algorithm, sheet_selection,
                                                                reuse_offcuts):
        rng = random.Random(seed)
        panels = [kw90(f"p{i}", rng.choice([428, 589, 634, 825.5, 918, 963, 968, 1056, 1263]),
                       rng.choice([362, 407, 492, 517, 612]), rng.randint(1, 20))
                  for i in range(rng.randint(2, 10))]
        kerf = rng.choice([0.0, 3.0])
        result = optimize(panels, kerf=kerf, algorithm=algorithm, candidates=KW90_STOCK,
                          sheet_selection=sheet_selection, reuse_offcuts=reuse_offcuts)
        assert_valid(result, panels, kerf=kerf)
        assert result.unplaced_panels == []
        assert {s.sheet.name for s in result.placement_results} <= {s.name for s in KW90_STOCK}


class TestStockMatching:
    def test_material_and_thickness_select_the_stock(self):
        sheets = [stock(968, 2062), SteelSheet(width=968, height=2062, thickness=0.6, material="KW90"),
                  SteelSheet(width=968, height=2062, thickness=0.5, material="SE/E8")]
        assert matching_stock_sheets(sheets, "KW-90", 0.5) == [sheets[0]]
        assert matching_stock_sheets(sheets, "kw90", 0.6) == [sheets[1]]
        assert matching_stock_sheets(sheets, "SGCC", 0.5) == []

    def test_processor_cuts_from_matching_stock_and_falls_back_to_the_template(self):
        panels = [kw90("lux", 968, 612, 3), panel("other", 600, 900, 2)]
        result = IndividualMaterialProcessor(stock_sheets=KW90_STOCK).process_all_materials(panels, kerf_width=0.0)
        by_material = {r.batch.material_type: r for r in result.processing_results}
        assert used_sheets(by_material["KW90"]) == {"KW90 0.5X968X612": 3}
        assert {(s.sheet.width, s.sheet.height) for s in by_material["SGCC"].placement_results} == {(1500, 3100)}


class TestOffcutReuse:
    """Other panel sizes go into what a sheet's grid leaves over (残材の再利用)."""

    LONG_SHEET = [stock(1268, 2062)]

    def test_small_panels_are_cut_from_the_leftover_of_a_sheet(self):
        """From the production sample: 2 x 1268x612 on a 1268x2062 sheet, and 2 x 589x612
        (marked 残材/多数子 there) from what that sheet leaves."""
        panels = [kw90("large", 1268, 612, 2), kw90("small", 589, 612, 2)]
        result = optimize(panels, algorithm=ALGORITHM_GRID, candidates=self.LONG_SHEET)
        assert_valid(result, panels)
        assert len(result.placement_results) == 1
        from_offcut = {pp.panel.id: pp.from_offcut for pp in result.placement_results[0].panels}
        assert from_offcut == {"large_1": False, "large_2": False, "small_1": True, "small_2": True}

    def test_without_reuse_each_size_gets_its_own_sheet(self):
        panels = [kw90("large", 1268, 612, 2), kw90("small", 589, 612, 2)]
        result = optimize(panels, algorithm=ALGORITHM_GRID, candidates=self.LONG_SHEET, reuse_offcuts=False)
        assert_valid(result, panels)
        assert len(result.placement_results) == 2
        assert not any(pp.from_offcut for s in result.placement_results for pp in s.panels)

    def test_unused_leftover_is_reported(self):
        panels = [kw90("large", 1268, 612, 2)]
        result = optimize(panels, algorithm=ALGORITHM_GRID, candidates=self.LONG_SHEET)
        assert result.placement_results[0].offcuts == [(0.0, 1224.0, 1268, 838.0)]

    def test_leftover_beside_and_beyond_the_grid(self):
        panels = [panel("main", 968, 712, 4), panel("side", 500, 1000, 3), panel("end", 700, 240, 1)]
        result = optimize(panels, algorithm=ALGORITHM_GRID)
        assert_valid(result, panels)
        assert len(result.placement_results) == 1
        placed = {pp.panel.id: (pp.x, pp.y, pp.from_offcut) for pp in result.placement_results[0].panels}
        assert placed["side_1"] == (968.0, 0.0, True)      # strip beside the 968-wide stack
        assert placed["end"] == (0.0, 2848.0, True)        # strip beyond the four rows

    def test_kerf_is_kept_around_reused_leftovers(self):
        panels = [panel("main", 968, 712, 4), panel("side", 500, 1000, 3), panel("end", 700, 240, 2)]
        result = optimize(panels, kerf=3.0, algorithm=ALGORITHM_GRID)
        assert_valid(result, panels, kerf=3.0)
        assert result.unplaced_panels == []

    def test_reuse_never_needs_more_sheets(self):
        rng = random.Random(7)
        for _ in range(20):
            panels = [kw90(f"p{i}", rng.choice([428, 589, 634, 825.5, 918, 963, 968, 1056, 1263]),
                           rng.choice([362, 407, 492, 517, 612]), rng.randint(1, 20))
                      for i in range(rng.randint(2, 10))]
            with_reuse = optimize(panels, algorithm=ALGORITHM_GRID, candidates=KW90_STOCK,
                                  sheet_selection=SHEET_SELECTION_FEWEST)
            without = optimize(panels, algorithm=ALGORITHM_GRID, candidates=KW90_STOCK,
                               sheet_selection=SHEET_SELECTION_FEWEST, reuse_offcuts=False)
            assert len(with_reuse.placement_results) <= len(without.placement_results)

    def test_single_size_batch_is_unchanged(self):
        result = optimize([panel("demo", 968, 712, 12)], algorithm=ALGORITHM_GRID)
        assert [len(s.panels) for s in result.placement_results] == [4, 4, 4]

    def test_shelf_reports_its_leftovers_too(self):
        panels = [kw90("a", 968, 612, 2)]
        result = optimize(panels, algorithm=ALGORITHM_SHELF, candidates=[stock(968, 2062)])
        assert_valid(result, panels)
        assert result.placement_results[0].offcuts == [(0.0, 1224.0, 968, 838.0)]
