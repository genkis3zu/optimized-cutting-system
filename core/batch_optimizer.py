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

        layout = self._grid(panel.cutting_width, panel.cutting_height, sheet, kerf_width, rotated=False)
        if layout is None and allow_rotation:
            layout = self._grid(panel.cutting_height, panel.cutting_width, sheet, kerf_width, rotated=True)
        return layout

    def _grid(
        self,
        cell_width: float,
        cell_height: float,
        sheet: SteelSheet,
        kerf_width: float,
        rotated: bool
    ) -> Optional[GridLayout]:
        """Grid of cell_width x cell_height cells separated by the kerf, or None if none fits"""
        columns = int((sheet.width + kerf_width + EPSILON) // (cell_width + kerf_width))
        rows = int((sheet.height + kerf_width + EPSILON) // (cell_height + kerf_width))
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

        for panel in panels:
            orientation = self._fitting_orientation(panel, current_x, current_y, sheet)

            if orientation is None and row_height > 0:
                # Does not fit in the current row: try the start of a new one
                next_y = current_y + row_height + kerf_width
                orientation = self._fitting_orientation(panel, 0.0, next_y, sheet)
                if orientation is not None:
                    current_x, current_y, row_height = 0.0, next_y, 0.0

            if orientation is None:
                continue  # Left for the next sheet

            width, height, rotated = orientation
            placed_panels.append(PlacedPanel(panel=panel, x=current_x, y=current_y, rotated=rotated))
            current_x += width + kerf_width
            row_height = max(row_height, height)

        return PlacementResult(
            sheet_id=sheet_id,
            material_block=sheet.material,
            sheet=sheet,
            panels=placed_panels,
            algorithm="ComplexAlgorithm_FirstFit"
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
        sheet_selection: str = SHEET_SELECTION_YIELD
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
        """
        if algorithm not in ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm}")
        if sheet_selection not in SHEET_SELECTIONS:
            raise ValueError(f"Unknown sheet selection: {sheet_selection}")

        start_time = time.time()
        self.logger.info(f"Optimizing batch {batch.material_type} with algorithm {algorithm}")

        results = []
        if algorithm in (ALGORITHM_AUTO, ALGORITHM_GRID):
            results.append(self._optimize_by_size(batch, kerf_width, sheet_selection))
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
        sheet_selection: str = SHEET_SELECTION_YIELD
    ) -> ProcessingResult:
        """
        Lay out each panel size on its own sheets as a grid
        パネルサイズごとに、専用のシートへグリッド状に配置

        Rows of the batch with the same cutting size (e.g. separate orders) are
        handled together. For every new sheet the candidate stock sheet that
        suits the remaining quantity best is used.
        """
        groups = {}
        for panel in batch.get_individual_panels():
            groups.setdefault((panel.cutting_width, panel.cutting_height), []).append(panel)

        placement_results = []
        unplaced_panels = []

        # Largest panels first, so sheet numbers follow the same order as the shelf algorithm
        for size in sorted(groups, key=lambda size: size[0] * size[1], reverse=True):
            remaining = groups[size]
            allow_rotation = all(panel.allow_rotation for panel in remaining)

            # Layouts do not depend on the quantity, so work them out once per size
            layouts = []
            for sheet in batch.candidate_sheets:
                layout = self.simple_calculator.plan_layout(remaining[0], sheet, kerf_width, allow_rotation)
                if layout is not None:
                    layouts.append((sheet, layout))

            while remaining and layouts:
                attempts = [
                    self.simple_calculator.place_on_sheet(
                        remaining[:layout.capacity], layout, sheet, kerf_width,
                        sheet_id=len(placement_results) + 1
                    )
                    for sheet, layout in layouts
                ]
                result = max(attempts, key=lambda attempt: sheet_choice_key(attempt, sheet_selection))
                placement_results.append(result)
                remaining = remaining[len(result.panels):]

            unplaced_panels.extend(remaining)

        return ProcessingResult(
            batch=batch,
            placement_results=placement_results,
            unplaced_panels=unplaced_panels,
            algorithm_used="SimpleMath"
        )

