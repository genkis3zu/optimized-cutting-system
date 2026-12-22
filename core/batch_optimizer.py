#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Material batch optimizer with simple math and algorithm selection
単純計算とアルゴリズム選択による材料バッチ最適化
"""

import logging
import time
from typing import List, Optional, Tuple
from dataclasses import dataclass

from models.core_models import Panel, SteelSheet, PlacedPanel, PlacementResult
from models.batch_models import MaterialBatch, ProcessingResult, BatchStatus


# Tolerance for floating point comparisons of millimetre dimensions
EPSILON = 1e-6

# Placement algorithms (アルゴリズム)
ALGORITHM_AUTO = "auto"     # 自動: run both and keep the better result
ALGORITHM_GRID = "grid"     # サイズ別グリッド: one panel size per sheet, laid out as a grid
ALGORITHM_SHELF = "shelf"   # 棚方式: rows of mixed sizes, largest first
ALGORITHMS = (ALGORITHM_AUTO, ALGORITHM_GRID, ALGORITHM_SHELF)

# How the next sheet is picked when several stock sheets are available (母材の選び方)
SHEET_SELECTION_YIELD = "yield"     # 歩留まり優先: the sheet with the least waste
SHEET_SELECTION_FEWEST = "fewest"   # 枚数優先: the sheet that takes the most panels
SHEET_SELECTIONS = (SHEET_SELECTION_YIELD, SHEET_SELECTION_FEWEST)


def sheet_choice_key(result: PlacementResult, sheet_selection: str) -> Tuple:
    """
    Sort key to compare what candidate sheets would hold next (larger is better)
    候補シートの配置結果を比べるためのキー（大きいほど良い）
    """
    efficiency = round(result.efficiency, 6)
    count = len(result.panels)
    if sheet_selection == SHEET_SELECTION_FEWEST:
        return (count, efficiency, -result.sheet.area)
    return (efficiency, count, -result.sheet.area)


# Remainders narrower than the smallest panel (50mm) are scrap, not offcuts worth listing or filling
MIN_OFFCUT_SIZE = 50.0


@dataclass(frozen=True)
class Rect:
    """
    Rectangle on a sheet (mm, origin at the sheet's bottom-left corner)
    シート上の長方形
    """
    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)

    @property
    def is_usable(self) -> bool:
        """Large enough to hold a panel or to keep as an offcut"""
        return self.width >= MIN_OFFCUT_SIZE - EPSILON and self.height >= MIN_OFFCUT_SIZE - EPSILON

    def as_tuple(self) -> Tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)


@dataclass(frozen=True)
class GridLayout:
    """
    Grid of identical cells on one sheet
    1枚のシート上の同一サイズセルのグリッド
    """
    columns: int
    rows: int
    cell_width: float   # footprint on the sheet (after rotation)
    cell_height: float
    rotated: bool = False

    @property
    def capacity(self) -> int:
        """Panels that fit on one sheet"""
        return self.columns * self.rows


class SimpleMathCalculator:
    """
    Simple mathematical calculator for straightforward panel layouts
    単純なパネル配置用の数学計算機
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def plan_layout(
        self,
        panel: Panel,
        sheet: SteelSheet,
        kerf_width: float = 3.0,
        allow_rotation: Optional[bool] = None
    ) -> Optional[GridLayout]:
        """
        Work out how panels of one size are laid out on a sheet
        単一サイズパネルのシート上の並べ方を計算

        The panel is kept in its given orientation when it fits; it is rotated
        only when that is the only way to fit it and rotation is allowed.
        Returns None when not even one panel fits.

        Example: 968x712 panel on 1500x3100 sheet -> 1 column x 4 rows
        例: 1500x3100シートに968x712パネル -> 1列 x 4行
        """
        if allow_rotation is None:
            allow_rotation = panel.allow_rotation
        return self.plan_layout_in(panel, sheet.width, sheet.height, kerf_width, allow_rotation)

    def plan_layout_in(
        self,
        panel: Panel,
        width: float,
        height: float,
        kerf_width: float,
        allow_rotation: bool
    ) -> Optional[GridLayout]:
        """Same as plan_layout, for any rectangle (a whole sheet or what is left of one)"""
        layout = self._grid(panel.cutting_width, panel.cutting_height, width, height, kerf_width, rotated=False)
        if layout is None and allow_rotation:
            layout = self._grid(panel.cutting_height, panel.cutting_width, width, height, kerf_width, rotated=True)
        return layout

    def _grid(
        self,
        cell_width: float,
        cell_height: float,
        width: float,
        height: float,
        kerf_width: float,
        rotated: bool
    ) -> Optional[GridLayout]:
        """Grid of cell_width x cell_height cells separated by the kerf, or None if none fits"""
        columns = int((width + kerf_width + EPSILON) // (cell_width + kerf_width))
        rows = int((height + kerf_width + EPSILON) // (cell_height + kerf_width))
        if columns < 1 or rows < 1:
            return None
        return GridLayout(columns, rows, cell_width, cell_height, rotated)

    def place_on_sheet(
        self,
        panels: List[Panel],
        layout: GridLayout,
        sheet: SteelSheet,
        kerf_width: float,
        sheet_id: int = 1
    ) -> PlacementResult:
        """
        Place individual panels (at most layout.capacity) on one sheet, row by row
        個別パネル（最大 layout.capacity 枚）を1枚のシートに行ごとに配置
        """
        if len(panels) > layout.capacity:
            raise ValueError(f"{len(panels)} panels do not fit a layout of {layout.capacity}")

        placed_panels = []
        for index, panel in enumerate(panels):
            row, column = divmod(index, layout.columns)
            placed_panels.append(PlacedPanel(
                panel=panel,
                x=column * (layout.cell_width + kerf_width),
                y=row * (layout.cell_height + kerf_width),
                rotated=layout.rotated
            ))

        algorithm = "SimpleMath_VerticalStack" if layout.columns == 1 else "SimpleMath_Grid"
        return PlacementResult(
            sheet_id=sheet_id,
            material_block=sheet.material,
            sheet=sheet,
            panels=placed_panels,
            algorithm=algorithm
        )

    def calculate_single_size_placement(
        self,
        panel: Panel,
        sheet: SteelSheet,
        kerf_width: float = 3.0
    ) -> Optional[PlacementResult]:
        """
        Place up to panel.quantity panels of one size on a single sheet
        単一サイズパネルを1枚のシートに最大 panel.quantity 枚配置

        Returns None when the panel does not fit the sheet at all.
        """
        layout = self.plan_layout(panel, sheet, kerf_width)
        if layout is None:
            return None

        count = min(layout.capacity, panel.quantity)
        individual_panels = [
            Panel(
                id=f"{panel.id}_{i+1}",
                width=panel.width,
                height=panel.height,
                quantity=1,
                material=panel.material,
                thickness=panel.thickness,
                priority=panel.priority,
                allow_rotation=panel.allow_rotation,
                block_order=panel.block_order,
                pi_code=panel.pi_code,
                expanded_width=panel.expanded_width,
                expanded_height=panel.expanded_height,
                color=panel.color
            )
            for i in range(count)
        ]
        result = self.place_on_sheet(individual_panels, layout, sheet, kerf_width)
        self.logger.info(
            f"{result.algorithm}: {count} panels ({layout.columns}x{layout.rows}), "
            f"efficiency: {result.efficiency:.1%}"
        )
        return result


class SheetFill:
    """
    One sheet being filled: a grid of the main panel size, then other sizes in what is left
    1枚のシートへの配置: 主サイズをグリッドで並べ、余り（残材）に他のサイズを入れる

    Every placement is a grid in the corner of a free rectangle. What remains of
    that rectangle is split into rectangles by edge-to-edge cuts, so the whole
    sheet can be cut with a guillotine.

    Panels are taken from the front of each size group; `taken` records how many
    per size, so trying several sheets does not disturb the groups.
    """

    def __init__(self, calculator: SimpleMathCalculator, groups: dict, kerf_width: float):
        self.calculator = calculator
        self.groups = groups
        self.kerf_width = kerf_width
        self.taken = {}
        self.placed_panels: List[PlacedPanel] = []
        self.offcuts: List[Rect] = []
        self.main_layout: Optional[GridLayout] = None

    def remaining(self, size) -> List[Panel]:
        """Panels of a size not yet placed, on this sheet or earlier ones"""
        return self.groups[size][self.taken.get(size, 0):]

    def _layout(self, size, rect: Rect) -> Optional[GridLayout]:
        panels = self.remaining(size)
        if not panels:
            return None
        allow_rotation = all(panel.allow_rotation for panel in panels)
        return self.calculator.plan_layout_in(panels[0], rect.width, rect.height, self.kerf_width, allow_rotation)

    def place(self, rect: Rect, size, from_offcut: bool) -> Optional[List[Rect]]:
        """
        Place as many panels of one size as fit (and remain) in the rectangle's corner

        Returns the rectangles left over, or None when no panel of that size fits.
        """
        layout = self._layout(size, rect)
        if layout is None:
            return None
        if not from_offcut:
            self.main_layout = layout

        panels = self.remaining(size)[:layout.capacity]
        step_x = layout.cell_width + self.kerf_width
        step_y = layout.cell_height + self.kerf_width
        for index, panel in enumerate(panels):
            row, column = divmod(index, layout.columns)
            self.placed_panels.append(PlacedPanel(
                panel=panel,
                x=rect.x + column * step_x,
                y=rect.y + row * step_y,
                rotated=layout.rotated,
                from_offcut=from_offcut
            ))
        self.taken[size] = self.taken.get(size, 0) + len(panels)

        return self._leftovers(rect, layout, len(panels))

    def _leftovers(self, rect: Rect, layout: GridLayout, count: int) -> List[Rect]:
        """Rectangles left of `rect` after a grid of `count` panels in its corner"""
        kerf = self.kerf_width
        step_x = layout.cell_width + kerf
        step_y = layout.cell_height + kerf

        rows_used = -(-count // layout.columns)
        in_last_row = count - (rows_used - 1) * layout.columns
        columns_used = layout.columns if rows_used > 1 else in_last_row
        block_width = columns_used * step_x - kerf
        block_height = rows_used * step_y - kerf

        beside_x, beside_width = rect.x + block_width + kerf, rect.width - block_width - kerf
        beyond_y, beyond_height = rect.y + block_height + kerf, rect.height - block_height - kerf

        # Two ways to cut the block off: across the full width first, or down the full height first.
        # Keep the one that leaves the larger single piece.
        across_first = [Rect(rect.x, beyond_y, rect.width, beyond_height),
                        Rect(beside_x, rect.y, beside_width, block_height)]
        down_first = [Rect(beside_x, rect.y, beside_width, rect.height),
                      Rect(rect.x, beyond_y, block_width, beyond_height)]
        leftovers = max(across_first, down_first, key=lambda rects: max(r.area for r in rects))

        # An incomplete last row leaves its unused end
        if rows_used > 1 and in_last_row < layout.columns:
            leftovers = leftovers + [Rect(
                rect.x + in_last_row * step_x,
                rect.y + (rows_used - 1) * step_y,
                block_width - in_last_row * step_x,
                layout.cell_height
            )]

        return [leftover for leftover in leftovers if leftover.is_usable]

    def fill(self, rect: Rect) -> None:
        """Put panels into a leftover rectangle, largest covered area first, and into what that leaves"""
        best_size, best_area = None, 0.0
        for size in self.groups:
            layout = self._layout(size, rect)
            if layout is None:
                continue
            count = min(layout.capacity, len(self.remaining(size)))
            area = count * layout.cell_width * layout.cell_height
            if area > best_area:
                best_size, best_area = size, area

        if best_size is None:
            self.offcuts.append(rect)
            return

        for leftover in self.place(rect, best_size, from_offcut=True):
            self.fill(leftover)

    def result(self, sheet: SteelSheet, sheet_id: int) -> PlacementResult:
        """The sheet as a placement result"""
        columns = self.main_layout.columns if self.main_layout else 0
        return PlacementResult(
            sheet_id=sheet_id,
            material_block=sheet.material,
            sheet=sheet,
            panels=self.placed_panels,
            algorithm="SimpleMath_VerticalStack" if columns == 1 else "SimpleMath_Grid",
            offcuts=[rect.as_tuple() for rect in self.offcuts]
        )


class ComplexAlgorithmOptimizer:
    """
    Complex algorithm optimizer for cases where simple math is insufficient
    単純計算では不十分な場合の複雑アルゴリズム最適化
    """

    def __init__(self):
        self.logger = logging.getLogger(__name__)

    def optimize_complex_batch(
        self,
        batch: MaterialBatch,
        kerf_width: float = 3.0,
        sheet_selection: str = SHEET_SELECTION_YIELD
    ) -> ProcessingResult:
        """
        Optimize a batch of mixed panel sizes, sheet by sheet
        サイズ混在のバッチをシートごとに最適化

        For every new sheet each candidate stock sheet is tried with the
        panels still to place, and the best one is used.
        """
        individual_panels = batch.get_individual_panels()
        individual_panels.sort(key=lambda p: p.cutting_area, reverse=True)

        placement_results = []
        unplaced_panels = individual_panels
        sheet_id = 1

        while unplaced_panels:
            attempts = [
                self._pack_single_sheet(unplaced_panels, sheet, kerf_width, sheet_id)
                for sheet in batch.candidate_sheets
            ]
            result = max(attempts, key=lambda attempt: sheet_choice_key(attempt, sheet_selection))
            if not result.panels:  # No panels could be placed
                break

            placement_results.append(result)

            # Track placed panels by object, not by id: ids are not guaranteed
            # unique, and matching on them would drop every panel sharing one.
            placed = {id(placed_panel.panel) for placed_panel in result.panels}
            unplaced_panels = [panel for panel in unplaced_panels if id(panel) not in placed]
            sheet_id += 1

        return ProcessingResult(
            batch=batch,
            placement_results=placement_results,
            unplaced_panels=unplaced_panels,
            algorithm_used="ComplexAlgorithm_FirstFit"
        )

    def _pack_single_sheet(
        self,
        panels: List[Panel],
        sheet: SteelSheet,
        kerf_width: float,
        sheet_id: int
    ) -> PlacementResult:
        """
        Pack panels into a single sheet in rows (shelves), first fit
        単一シートにパネルを行（棚）単位のfirst-fitで配置

        Rows span the sheet width, so the result can always be cut with
        edge-to-edge cuts: one cut per row, then one per panel within a row.
        """
        placed_panels = []
        current_x = 0.0
        current_y = 0.0
        row_height = 0.0
        finished_rows = []  # (x after the last panel, y, height) of rows that were closed

        for panel in panels:
            orientation = self._fitting_orientation(panel, current_x, current_y, sheet)

            if orientation is None and row_height > 0:
                # Does not fit in the current row: try the start of a new one
                next_y = current_y + row_height + kerf_width
                orientation = self._fitting_orientation(panel, 0.0, next_y, sheet)
                if orientation is not None:
                    finished_rows.append((current_x, current_y, row_height))
                    current_x, current_y, row_height = 0.0, next_y, 0.0

            if orientation is None:
                continue  # Left for the next sheet

            width, height, rotated = orientation
            placed_panels.append(PlacedPanel(panel=panel, x=current_x, y=current_y, rotated=rotated))
            current_x += width + kerf_width
            row_height = max(row_height, height)

        # What is left: the end of every row, and the strip beyond the last row
        offcuts = []
        if placed_panels:
            rows = finished_rows + [(current_x, current_y, row_height)]
            leftovers = [Rect(x, y, sheet.width - x, height) for x, y, height in rows]
            beyond = current_y + row_height + kerf_width
            leftovers.append(Rect(0.0, beyond, sheet.width, sheet.height - beyond))
            offcuts = [rect.as_tuple() for rect in leftovers if rect.is_usable]

        return PlacementResult(
            sheet_id=sheet_id,
            material_block=sheet.material,
            sheet=sheet,
            panels=placed_panels,
            algorithm="ComplexAlgorithm_FirstFit",
            offcuts=offcuts
        )

    def _fitting_orientation(
        self,
        panel: Panel,
        x: float,
        y: float,
        sheet: SteelSheet
    ) -> Optional[Tuple[float, float, bool]]:
        """First orientation (width, height, rotated) of the panel that fits at (x, y)"""
        orientations = [(panel.cutting_width, panel.cutting_height, False)]
        if panel.allow_rotation:
            orientations.append((panel.cutting_height, panel.cutting_width, True))

        for width, height, rotated in orientations:
            if self._fits_at_position(x, y, width, height, sheet):
                return width, height, rotated
        return None

    def _fits_at_position(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        sheet: SteelSheet
    ) -> bool:
        """Check if panel fits at given position"""
        return (x + width <= sheet.width + EPSILON and
                y + height <= sheet.height + EPSILON)


class MaterialBatchOptimizer:
    """
    Main optimizer for material batches
    材料バッチのメイン最適化器
    """

    def __init__(self):
        self.simple_calculator = SimpleMathCalculator()
        self.complex_optimizer = ComplexAlgorithmOptimizer()
        self.logger = logging.getLogger(__name__)

    def optimize_batch(
        self,
        batch: MaterialBatch,
        kerf_width: float = 3.0,
        algorithm: str = ALGORITHM_AUTO,
        sheet_selection: str = SHEET_SELECTION_YIELD,
        reuse_offcuts: bool = True
    ) -> ProcessingResult:
        """
        Optimize a material batch with the chosen algorithm
        選択されたアルゴリズムで材料バッチを最適化

        algorithm:
            "grid"  - one panel size per sheet, laid out as a grid (サイズ別グリッド)
            "shelf" - rows of mixed sizes, largest first (棚方式)
            "auto"  - run both and keep the better result: fewer unplaced panels,
                      then higher efficiency, then fewer sheets (grid wins ties)
        sheet_selection: how the next sheet is picked among batch.candidate_sheets
        reuse_offcuts: with "grid", put other panel sizes into what a sheet's grid
            leaves over (残材の再利用). "shelf" mixes sizes on a sheet either way.
        """
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        if sheet_selection not in SHEET_SELECTIONS:
            raise ValueError(f"Unknown sheet selection: {sheet_selection}")

        start_time = time.time()
        self.logger.info(f"Optimizing batch {batch.material_type} with algorithm {algorithm}")

        results = []
        if algorithm in (ALGORITHM_AUTO, ALGORITHM_GRID):
            results.append(self._optimize_by_size(batch, kerf_width, sheet_selection, reuse_offcuts))
        if algorithm in (ALGORITHM_AUTO, ALGORITHM_SHELF):
            results.append(self.complex_optimizer.optimize_complex_batch(batch, kerf_width, sheet_selection))

        result = min(results, key=lambda r: (
            len(r.unplaced_panels), -round(r.efficiency, 6), len(r.placement_results)
        ))
        result.processing_time = time.time() - start_time

        # Update batch status
        if result.efficiency >= 0.7 and not result.unplaced_panels:
            batch.status = BatchStatus.COMPLETED
        else:
            batch.status = BatchStatus.LOW_EFFICIENCY

        return result

    def _optimize_by_size(
        self,
        batch: MaterialBatch,
        kerf_width: float,
        sheet_selection: str = SHEET_SELECTION_YIELD,
        reuse_offcuts: bool = True
    ) -> ProcessingResult:
        """
        Lay out each panel size on its own sheets as a grid
        パネルサイズごとに、専用のシートへグリッド状に配置

        Rows of the batch with the same cutting size (e.g. separate orders) are
        handled together. With reuse_offcuts, what the grid leaves of a sheet is
        filled with panels of the other sizes. For every new sheet each candidate
        stock sheet is tried, and the one that ends up best is used.
        """
        groups = {}
        for panel in batch.get_individual_panels():
            groups.setdefault((panel.cutting_width, panel.cutting_height), []).append(panel)
        # Largest panels first, so sheet numbers follow the same order as the shelf algorithm
        groups = {size: groups[size] for size in sorted(groups, key=lambda size: size[0] * size[1], reverse=True)}

        placement_results = []
        unplaced_panels = []

        for main_size in groups:
            while groups[main_size]:
                attempts = []
                for sheet in batch.candidate_sheets:
                    sheet_fill = SheetFill(self.simple_calculator, groups, kerf_width)
                    leftovers = sheet_fill.place(Rect(0.0, 0.0, sheet.width, sheet.height), main_size, from_offcut=False)
                    if leftovers is None:
                        continue  # this size does not fit this sheet

                    for leftover in leftovers:
                        if reuse_offcuts:
                            sheet_fill.fill(leftover)
                        else:
                            sheet_fill.offcuts.append(leftover)
                    attempts.append((sheet_fill.result(sheet, len(placement_results) + 1), sheet_fill.taken))

                if not attempts:
                    # Fits no candidate sheet
                    unplaced_panels.extend(groups[main_size])
                    groups[main_size] = []
                    break

                result, taken = max(attempts, key=lambda attempt: sheet_choice_key(attempt[0], sheet_selection))
                placement_results.append(result)
                for size, count in taken.items():
                    groups[size] = groups[size][count:]

        return ProcessingResult(
            batch=batch,
            placement_results=placement_results,
            unplaced_panels=unplaced_panels,
            algorithm_used="SimpleMath"
        )
