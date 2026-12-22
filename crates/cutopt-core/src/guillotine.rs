//! Guillotine packing of one sheet.
//!
//! The sheet is kept as a list of disjoint free rectangles. Placing a piece in
//! the bottom-left corner of a free rectangle splits the rest of it into at
//! most two new free rectangles with one edge-to-edge cut each, so every
//! layout produced here can be cut with a guillotine shear, and the cuts are
//! recorded in an order that can be executed as is.

use crate::model::{Cut, CutDirection, EPS};

/// A piece to place: its blank size and whether it may be turned 90°.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Piece {
    /// Index of the panel this piece belongs to.
    pub panel: usize,
    pub w: f64,
    pub h: f64,
    pub can_rotate: bool,
}

impl Piece {
    pub fn area(&self) -> f64 {
        self.w * self.h
    }

    /// True when the piece fits an empty `width` × `height` area in some
    /// allowed orientation.
    pub fn fits(&self, width: f64, height: f64) -> bool {
        (self.w <= width + EPS && self.h <= height + EPS)
            || (self.can_rotate && self.h <= width + EPS && self.w <= height + EPS)
    }
}

/// Which free rectangle to use for a piece.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitRule {
    /// The oldest free rectangle that takes the piece.
    First,
    /// Smallest leftover area.
    BestArea,
    /// Smallest leftover along the tighter side.
    BestShortSide,
    /// Lowest, then leftmost.
    BottomLeft,
}

/// How to cut the rest of a free rectangle after placing a piece in its corner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SplitRule {
    /// First cut horizontal: the strip above keeps the full width.
    Horizontal,
    /// First cut vertical: the strip to the right keeps the full height.
    Vertical,
    /// First cut along the shorter leftover.
    ShorterLeftover,
    /// First cut along the longer leftover.
    LongerLeftover,
}

/// Which way round to try a piece that may be turned.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Orientation {
    /// Whichever scores better under the fit rule.
    Any,
    /// As drawn; turned only when it does not fit as drawn.
    Upright,
    /// Turned 90°; as drawn only when it does not fit turned.
    Turned,
}

/// One combination of packing rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Strategy {
    pub fit: FitRule,
    pub split: SplitRule,
    pub orientation: Orientation,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct FreeRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
    /// Order of creation, for [`FitRule::First`].
    seq: usize,
}

/// A piece placed by [`SheetPacker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub panel: usize,
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub rotated: bool,
}

/// Packs pieces onto one sheet.
#[derive(Debug, Clone)]
pub struct SheetPacker {
    kerf: f64,
    strategy: Strategy,
    free: Vec<FreeRect>,
    next_seq: usize,
    pub placed: Vec<Placed>,
    pub cuts: Vec<Cut>,
    pub used_area: f64,
}

impl SheetPacker {
    pub fn new(width: f64, height: f64, kerf: f64, margin: f64, strategy: Strategy) -> Self {
        let mut free = Vec::new();
        let w = width - 2.0 * margin;
        let h = height - 2.0 * margin;
        if w > EPS && h > EPS {
            free.push(FreeRect {
                x: margin,
                y: margin,
                w,
                h,
                seq: 0,
            });
        }
        SheetPacker {
            kerf,
            strategy,
            free,
            next_seq: 1,
            placed: Vec::new(),
            cuts: Vec::new(),
            used_area: 0.0,
        }
    }

    /// Place the piece if any free rectangle takes it. Returns false when it
    /// does not fit anywhere.
    pub fn place(&mut self, piece: &Piece) -> bool {
        let turnable = piece.can_rotate && (piece.w - piece.h).abs() > EPS;
        let passes: &[&[bool]] = match (turnable, self.strategy.orientation) {
            (false, _) => &[&[false]],
            (true, Orientation::Any) => &[&[false, true]],
            (true, Orientation::Upright) => &[&[false], &[true]],
            (true, Orientation::Turned) => &[&[true], &[false]],
        };
        let Some((index, rotated)) = passes.iter().find_map(|pass| self.best_rect(piece, pass))
        else {
            return false;
        };
        let rect = self.free.swap_remove(index);
        let (w, h) = if rotated {
            (piece.h, piece.w)
        } else {
            (piece.w, piece.h)
        };
        self.split_rect(rect, w, h);
        self.placed.push(Placed {
            panel: piece.panel,
            x: rect.x,
            y: rect.y,
            w,
            h,
            rotated,
        });
        self.used_area += w * h;
        true
    }

    /// Best free rectangle and orientation among the given orientations
    /// (`true` = turned), by the fit rule.
    fn best_rect(&self, piece: &Piece, orientations: &[bool]) -> Option<(usize, bool)> {
        let mut best: Option<(usize, bool, (f64, f64))> = None;
        for (i, rect) in self.free.iter().enumerate() {
            for &rotated in orientations {
                let (w, h) = if rotated {
                    (piece.h, piece.w)
                } else {
                    (piece.w, piece.h)
                };
                if w > rect.w + EPS || h > rect.h + EPS {
                    continue;
                }
                let score = match self.strategy.fit {
                    FitRule::First => (rect.seq as f64, 0.0),
                    FitRule::BestArea => (rect.w * rect.h - w * h, (rect.w - w).min(rect.h - h)),
                    FitRule::BestShortSide => {
                        ((rect.w - w).min(rect.h - h), (rect.w - w).max(rect.h - h))
                    }
                    FitRule::BottomLeft => (rect.y, rect.x),
                };
                let better = match best {
                    None => true,
                    Some((_, _, b)) => {
                        score.0 < b.0 - EPS || ((score.0 - b.0).abs() <= EPS && score.1 < b.1 - EPS)
                    }
                };
                if better {
                    best = Some((i, rotated, score));
                }
            }
        }
        best.map(|(i, rotated, _)| (i, rotated))
    }

    fn split_rect(&mut self, rect: FreeRect, w: f64, h: f64) {
        // Space left beside and above the piece, before and after the blade.
        let gap_w = rect.w - w;
        let gap_h = rect.h - h;
        let free_w = gap_w - self.kerf;
        let free_h = gap_h - self.kerf;

        let horizontal_first = match self.strategy.split {
            SplitRule::Horizontal => true,
            SplitRule::Vertical => false,
            SplitRule::ShorterLeftover => gap_w <= gap_h,
            SplitRule::LongerLeftover => gap_w > gap_h,
        };

        let right_x = rect.x + w + self.kerf;
        let top_y = rect.y + h + self.kerf;

        if horizontal_first {
            // Cut across the whole rectangle above the piece, then cut the
            // piece off the strip that is left.
            if gap_h > EPS {
                self.push_cut(
                    CutDirection::Horizontal,
                    rect.y + h,
                    rect.x,
                    rect.x + rect.w,
                );
            }
            if gap_w > EPS {
                self.push_cut(CutDirection::Vertical, rect.x + w, rect.y, rect.y + h);
            }
            self.push_free(rect.x, top_y, rect.w, free_h);
            self.push_free(right_x, rect.y, free_w, h);
        } else {
            if gap_w > EPS {
                self.push_cut(CutDirection::Vertical, rect.x + w, rect.y, rect.y + rect.h);
            }
            if gap_h > EPS {
                self.push_cut(CutDirection::Horizontal, rect.y + h, rect.x, rect.x + w);
            }
            self.push_free(right_x, rect.y, free_w, rect.h);
            self.push_free(rect.x, top_y, w, free_h);
        }
    }

    /// The free rectangles that are left, largest first: the remainders the
    /// cuts made so far produce. Rectangles with an edge shorter than
    /// `min_size` are left out.
    pub fn offcuts(&self, min_size: f64) -> Vec<(f64, f64, f64, f64)> {
        let mut rects: Vec<(f64, f64, f64, f64)> = self
            .free
            .iter()
            .filter(|r| r.w >= min_size - EPS && r.h >= min_size - EPS)
            .map(|r| (r.x, r.y, r.w, r.h))
            .collect();
        rects.sort_by(|a, b| {
            (b.2 * b.3)
                .total_cmp(&(a.2 * a.3))
                .then(a.1.total_cmp(&b.1))
                .then(a.0.total_cmp(&b.0))
        });
        rects
    }

    fn push_free(&mut self, x: f64, y: f64, w: f64, h: f64) {
        if w > EPS && h > EPS {
            let seq = self.next_seq;
            self.next_seq += 1;
            self.free.push(FreeRect { x, y, w, h, seq });
        }
    }

    fn push_cut(&mut self, direction: CutDirection, position: f64, from: f64, to: f64) {
        let seq = self.cuts.len() + 1;
        self.cuts.push(Cut {
            seq,
            direction,
            position,
            from,
            to,
        });
    }
}

/// Check that rectangles `(x, y, w, h)` lie inside the sheet, keep `kerf`
/// between each other and can be separated by edge-to-edge cuts only.
pub fn check_layout(
    rects: &[(f64, f64, f64, f64)],
    width: f64,
    height: f64,
    kerf: f64,
) -> Result<(), String> {
    for (i, &(x, y, w, h)) in rects.iter().enumerate() {
        if x < -EPS || y < -EPS || x + w > width + EPS || y + h > height + EPS {
            return Err(format!("piece {i} is outside the sheet"));
        }
    }
    for i in 0..rects.len() {
        for j in i + 1..rects.len() {
            let (ax, ay, aw, ah) = rects[i];
            let (bx, by, bw, bh) = rects[j];
            let apart_x = ax + aw + kerf <= bx + EPS || bx + bw + kerf <= ax + EPS;
            let apart_y = ay + ah + kerf <= by + EPS || by + bh + kerf <= ay + EPS;
            if !apart_x && !apart_y {
                return Err(format!(
                    "pieces {i} and {j} overlap or are closer than the kerf"
                ));
            }
        }
    }
    if separable(rects) {
        Ok(())
    } else {
        Err("layout cannot be cut with guillotine cuts".to_string())
    }
}

/// True when the rectangles can be split apart by straight cuts that never
/// cross a rectangle, recursively.
fn separable(rects: &[(f64, f64, f64, f64)]) -> bool {
    if rects.len() <= 1 {
        return true;
    }
    for vertical in [true, false] {
        // Candidate cut lines are the far edges of the rectangles.
        for &(x, y, w, h) in rects {
            let line = if vertical { x + w } else { y + h };
            let mut low = Vec::new();
            let mut high = Vec::new();
            let mut crossed = false;
            for &r in rects {
                let (start, len) = if vertical { (r.0, r.2) } else { (r.1, r.3) };
                if start + len <= line + EPS {
                    low.push(r);
                } else if start >= line - EPS {
                    high.push(r);
                } else {
                    crossed = true;
                    break;
                }
            }
            if !crossed && !low.is_empty() && !high.is_empty() {
                // Any valid cut keeps a separable layout separable.
                return separable(&low) && separable(&high);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packer(
        width: f64,
        height: f64,
        kerf: f64,
        margin: f64,
        fit: FitRule,
        split: SplitRule,
    ) -> SheetPacker {
        let strategy = Strategy {
            fit,
            split,
            orientation: Orientation::Any,
        };
        SheetPacker::new(width, height, kerf, margin, strategy)
    }

    fn rects(p: &SheetPacker) -> Vec<(f64, f64, f64, f64)> {
        p.placed.iter().map(|r| (r.x, r.y, r.w, r.h)).collect()
    }

    #[test]
    fn exact_fit_needs_no_kerf_at_the_edges() {
        let mut p = packer(
            968.0,
            612.0,
            3.0,
            0.0,
            FitRule::BestArea,
            SplitRule::Horizontal,
        );
        let piece = Piece {
            panel: 0,
            w: 968.0,
            h: 612.0,
            can_rotate: false,
        };
        assert!(p.place(&piece));
        assert!(p.cuts.is_empty());
        assert!(!p.place(&piece));
    }

    #[test]
    fn kerf_is_kept_between_pieces() {
        // 3 × 500 = 1500 fits a 1500 wide sheet only with zero kerf.
        let piece = Piece {
            panel: 0,
            w: 500.0,
            h: 500.0,
            can_rotate: false,
        };
        let mut tight = packer(
            1500.0,
            500.0,
            0.0,
            0.0,
            FitRule::BottomLeft,
            SplitRule::Vertical,
        );
        assert_eq!((0..4).filter(|_| tight.place(&piece)).count(), 3);
        let mut kerf = packer(
            1500.0,
            500.0,
            3.0,
            0.0,
            FitRule::BottomLeft,
            SplitRule::Vertical,
        );
        assert_eq!((0..4).filter(|_| kerf.place(&piece)).count(), 2);
        check_layout(&rects(&kerf), 1500.0, 500.0, 3.0).unwrap();
        assert_eq!(kerf.placed[1].x, 503.0);
    }

    #[test]
    fn rotation_is_used_only_when_allowed() {
        let mut p = packer(
            300.0,
            1000.0,
            3.0,
            0.0,
            FitRule::BestArea,
            SplitRule::ShorterLeftover,
        );
        assert!(!p.place(&Piece {
            panel: 0,
            w: 900.0,
            h: 250.0,
            can_rotate: false
        }));
        assert!(p.place(&Piece {
            panel: 0,
            w: 900.0,
            h: 250.0,
            can_rotate: true
        }));
        assert!(p.placed[0].rotated);
        assert_eq!((p.placed[0].w, p.placed[0].h), (250.0, 900.0));
    }

    #[test]
    fn orientation_preference_is_followed() {
        let piece = Piece {
            panel: 0,
            w: 968.0,
            h: 712.0,
            can_rotate: true,
        };
        for (orientation, expected) in [(Orientation::Upright, 4), (Orientation::Turned, 6)] {
            let strategy = Strategy {
                fit: FitRule::BestArea,
                split: SplitRule::Horizontal,
                orientation,
            };
            let mut p = SheetPacker::new(1500.0, 3100.0, 3.0, 0.0, strategy);
            let count = (0..8).filter(|_| p.place(&piece)).count();
            assert_eq!(count, expected, "{orientation:?}");
            check_layout(&rects(&p), 1500.0, 3100.0, 3.0).unwrap();
        }
    }

    #[test]
    fn first_fit_takes_the_oldest_gap() {
        // After the first piece the gap above (older) and the gap beside it
        // both take the small piece; best-area picks the tighter one beside.
        let big = Piece {
            panel: 0,
            w: 1000.0,
            h: 400.0,
            can_rotate: false,
        };
        let small = Piece {
            panel: 1,
            w: 200.0,
            h: 300.0,
            can_rotate: false,
        };
        let mut first = packer(
            1500.0,
            3100.0,
            0.0,
            0.0,
            FitRule::First,
            SplitRule::Horizontal,
        );
        assert!(first.place(&big) && first.place(&small));
        assert_eq!((first.placed[1].x, first.placed[1].y), (0.0, 400.0));
        let mut best = packer(
            1500.0,
            3100.0,
            0.0,
            0.0,
            FitRule::BestArea,
            SplitRule::Horizontal,
        );
        assert!(best.place(&big) && best.place(&small));
        assert_eq!((best.placed[1].x, best.placed[1].y), (1000.0, 0.0));
    }

    #[test]
    fn margin_shrinks_the_usable_area() {
        let mut p = packer(
            1000.0,
            1000.0,
            0.0,
            10.0,
            FitRule::BestArea,
            SplitRule::Horizontal,
        );
        assert!(!p.place(&Piece {
            panel: 0,
            w: 1000.0,
            h: 500.0,
            can_rotate: false
        }));
        assert!(p.place(&Piece {
            panel: 0,
            w: 980.0,
            h: 500.0,
            can_rotate: false
        }));
        assert_eq!((p.placed[0].x, p.placed[0].y), (10.0, 10.0));
    }

    #[test]
    fn every_rule_gives_a_guillotine_layout() {
        let sizes = [
            (700.0, 900.0),
            (400.0, 1200.0),
            (650.0, 300.0),
            (300.0, 300.0),
            (820.0, 410.0),
            (250.0, 700.0),
            (500.0, 500.0),
            (120.0, 960.0),
            (330.0, 180.0),
            (90.0, 90.0),
            (610.0, 240.0),
            (150.0, 450.0),
            (275.0, 275.0),
            (480.0, 130.0),
            (60.0, 800.0),
        ];
        for fit in [
            FitRule::First,
            FitRule::BestArea,
            FitRule::BestShortSide,
            FitRule::BottomLeft,
        ] {
            for split in [
                SplitRule::Horizontal,
                SplitRule::Vertical,
                SplitRule::ShorterLeftover,
                SplitRule::LongerLeftover,
            ] {
                let mut p = packer(1500.0, 3100.0, 4.0, 5.0, fit, split);
                let mut count = 0;
                for round in 0..3 {
                    for (i, &(w, h)) in sizes.iter().enumerate() {
                        if p.place(&Piece {
                            panel: i,
                            w,
                            h,
                            can_rotate: (i + round) % 2 == 0,
                        }) {
                            count += 1;
                        }
                    }
                }
                assert!(count >= 10, "{fit:?}/{split:?} placed only {count}");
                check_layout(&rects(&p), 1500.0, 3100.0, 4.0)
                    .unwrap_or_else(|e| panic!("{fit:?}/{split:?}: {e}"));
                let area: f64 = p.placed.iter().map(|r| r.w * r.h).sum();
                assert!((area - p.used_area).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn check_layout_rejects_bad_layouts() {
        // Overlap.
        assert!(check_layout(
            &[(0.0, 0.0, 100.0, 100.0), (50.0, 50.0, 100.0, 100.0)],
            500.0,
            500.0,
            0.0
        )
        .is_err());
        // Out of the sheet.
        assert!(check_layout(&[(450.0, 0.0, 100.0, 100.0)], 500.0, 500.0, 0.0).is_err());
        // Closer than the kerf.
        assert!(check_layout(
            &[(0.0, 0.0, 100.0, 100.0), (101.0, 0.0, 100.0, 100.0)],
            500.0,
            500.0,
            3.0
        )
        .is_err());
        // Pinwheel: no overlap, but no edge-to-edge cut exists.
        let pinwheel = [
            (0.0, 0.0, 200.0, 100.0),
            (200.0, 0.0, 100.0, 200.0),
            (100.0, 200.0, 200.0, 100.0),
            (0.0, 100.0, 100.0, 200.0),
        ];
        assert!(check_layout(&pinwheel, 300.0, 300.0, 0.0).is_err());
    }
}
