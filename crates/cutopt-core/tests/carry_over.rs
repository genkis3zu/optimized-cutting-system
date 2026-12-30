//! The remnant loop over several plans: what one plan leaves is registered,
//! the next plan cuts from it, and the stock is kept in step.

use cutopt_core::guillotine::check_layout;
use cutopt_core::{
    offcut_groups, optimize, parse_panels, used_remnants, Catalog, Inventory, MaterialMap,
    OffcutGroup, PiTable, RemnantStock, RemnantUse, Settings, Solution,
};

const INPUT: &str = include_str!("../../../sample_data/input.txt");
const PI: &str = include_str!("../../../data/pi_codes.json");
const INVENTORY: &str = include_str!("../../../config/material_inventory.json");
const MAPPING: &str = include_str!("../../../config/material_mapping.json");

fn catalog(remnants: RemnantStock) -> Catalog {
    Catalog {
        pi: PiTable::from_json(PI).unwrap(),
        inventory: Inventory::from_json(INVENTORY).unwrap(),
        materials: MaterialMap::from_json(MAPPING).unwrap(),
        remnants,
    }
}

fn assert_valid(solution: &Solution) {
    for sheet in solution.materials.iter().flat_map(|m| &m.sheets) {
        let rects: Vec<_> = sheet
            .placements
            .iter()
            .map(|p| (p.x, p.y, p.w, p.h))
            .collect();
        check_layout(
            &rects,
            sheet.stock.width,
            sheet.stock.height,
            solution.settings.kerf,
        )
        .unwrap_or_else(|e| panic!("{}: {e}", sheet.stock.label()));
    }
}

fn new_sheet_area(solution: &Solution) -> f64 {
    solution
        .materials
        .iter()
        .flat_map(|m| &m.sheets)
        .filter(|s| !s.stock.remnant)
        .map(|s| s.stock.area())
        .sum()
}

fn keep_from(solution: &Solution, min_short_side: f64) -> Vec<OffcutGroup> {
    offcut_groups(solution)
        .into_iter()
        .filter(|g| g.short_side() >= min_short_side)
        .collect()
}

#[test]
fn leftovers_of_one_plan_feed_the_next() {
    let panels = parse_panels(INPUT).unwrap().panels;
    let settings = Settings::default();

    // First plan: nothing on hand.
    let first = optimize(&panels, &catalog(RemnantStock::default()), &settings);
    assert_eq!(first.pieces_placed, 477);
    assert_eq!(first.remnant_sheets(), 0);
    assert!(used_remnants(&first).is_empty());

    let groups = offcut_groups(&first);
    let left: u32 = groups.iter().map(|g| g.count).sum();
    let listed: usize = first
        .materials
        .iter()
        .flat_map(|m| &m.sheets)
        .map(|s| s.offcuts.len())
        .sum();
    assert_eq!(
        left as usize, listed,
        "every listed offcut is in exactly one group"
    );
    assert!(groups
        .windows(2)
        .all(|w| w[0].width * w[0].height >= w[1].width * w[1].height));

    let keep = keep_from(&first, 100.0);
    assert!(!keep.is_empty() && keep.len() < groups.len());
    let mut stock = RemnantStock::default();
    let done = stock.carry_over(&first, &keep, "2026-12-30", "切断計画 1");
    assert_eq!(done.used, 0);
    assert_eq!(done.added, keep.iter().map(|g| g.count).sum::<u32>());
    assert_eq!(done.added_ids.len(), keep.len());
    assert!(done.problems.is_empty());
    assert_eq!(stock.len(), keep.len());
    assert_eq!(stock.pieces(), done.added);
    assert_eq!(stock.items()[0].id, "R-0001");
    assert_eq!(stock.items()[0].registered_on, "2026-12-30");
    assert!(stock.items()[0].source.starts_with("切断計画 1 / "));
    assert!(stock.items().iter().all(|r| r.width.min(r.height) >= 100.0));
    // The stock survives its file format.
    assert_eq!(RemnantStock::from_json(&stock.to_json()).unwrap(), stock);

    // Second plan, same order: the remnants are cut first and fewer new
    // sheets are opened.
    let second = optimize(&panels, &catalog(stock.clone()), &settings);
    assert_valid(&second);
    assert_eq!(second.pieces_placed, 477);
    assert!(second.remnant_sheets() > 0);
    assert!(new_sheet_area(&second) < new_sheet_area(&first));
    let used = used_remnants(&second);
    assert_eq!(
        used.iter().map(|u| u.count as usize).sum::<usize>(),
        second.remnant_sheets()
    );
    for u in &used {
        let on_hand = stock
            .items()
            .iter()
            .find(|r| r.id == u.id)
            .expect("a registered remnant");
        assert!(
            u.count <= on_hand.quantity,
            "{} is used {} times, {} on hand",
            u.id,
            u.count,
            on_hand.quantity
        );
        assert!(u.label.starts_with("残材 "));
    }
    // Every remnant sheet has the size of the remnant it names.
    for sheet in second
        .materials
        .iter()
        .flat_map(|m| &m.sheets)
        .filter(|s| s.stock.remnant)
    {
        let r = stock
            .items()
            .iter()
            .find(|r| r.id == sheet.stock.code)
            .unwrap();
        assert_eq!(
            (sheet.stock.width, sheet.stock.height, sheet.stock.thickness),
            (r.width, r.height, r.thickness)
        );
        assert_eq!(sheet.stock.cost, 0.0);
    }

    // Confirming the second plan takes the used pieces out and adds its own leftovers.
    let before = stock.pieces();
    let keep = keep_from(&second, 100.0);
    let done = stock.carry_over(&second, &keep, "2026-12-31", "切断計画 2");
    assert!(done.problems.is_empty(), "{:?}", done.problems);
    assert_eq!(done.used as usize, second.remnant_sheets());
    assert_eq!(stock.pieces(), before - done.used + done.added);
    assert!(
        stock.items().iter().all(|r| r.quantity > 0),
        "rows used up are removed"
    );
    let ids: Vec<&str> = stock.items().iter().map(|r| r.id.as_str()).collect();
    let mut unique = ids.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), ids.len(), "numbers stay unique");

    // Left alone, the remnants do not show up in the plan at all.
    let off = Settings {
        remnants: RemnantUse::Off,
        ..settings
    };
    let third = optimize(&panels, &catalog(stock), &off);
    assert_eq!(third.remnant_sheets(), 0);
    assert_eq!(new_sheet_area(&third), new_sheet_area(&first));
}

#[test]
fn carry_over_only_takes_what_the_plan_and_the_stock_have() {
    let panels =
        parse_panels("id,width,height,quantity,material,thickness\nP,400,300,8,KW90,0.5\n")
            .unwrap()
            .panels;
    let stock =
        RemnantStock::from_table("残材番号,材質,板厚,幅,高さ,枚数\nR-0007,KW90,0.5,810,700,2\n")
            .unwrap()
            .0;
    let settings = Settings {
        allow_rotation: false,
        ..Settings::default()
    };
    let plan = optimize(&panels, &catalog(stock.clone()), &settings);
    assert_valid(&plan);
    // Each remnant takes four (two across, two up) and leaves a strip.
    assert_eq!(plan.remnant_sheets(), 2);
    let left = offcut_groups(&plan);
    assert!(!left.is_empty());

    // Asking for more than the plan leaves, or for a size it does not leave.
    let mut wanted = left.clone();
    for g in &mut wanted {
        g.count += 10;
    }
    wanted.push(OffcutGroup {
        material: "KW90".to_string(),
        thickness: 0.5,
        width: 1234.0,
        height: 567.0,
        count: 3,
        from: String::new(),
    });
    let mut updated = stock.clone();
    let done = updated.carry_over(&plan, &wanted, "", "");
    assert_eq!(done.used, 2);
    assert_eq!(done.added, left.iter().map(|g| g.count).sum::<u32>());
    assert!(
        updated.items().iter().all(|r| r.id != "R-0007"),
        "both pieces were used"
    );
    assert!(updated.items().iter().all(|r| r.width != 1234.0));
    // New numbers continue after the highest one that was in the stock.
    assert_eq!(done.added_ids[0], "R-0008");

    // The stock changed between planning and confirming.
    let mut fewer =
        RemnantStock::from_table("残材番号,材質,板厚,幅,高さ,枚数\nR-0007,KW90,0.5,810,700,1\n")
            .unwrap()
            .0;
    let done = fewer.carry_over(&plan, &[], "", "");
    assert_eq!(done.used, 1);
    assert_eq!(done.problems.len(), 1);
    assert!(done.problems[0].contains("R-0007"));
    let mut gone = RemnantStock::default();
    let done = gone.carry_over(&plan, &[], "", "");
    assert_eq!((done.used, done.problems.len()), (0, 1));
    assert!(gone.is_empty());
}
