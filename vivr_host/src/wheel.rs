//! (0.5.41) Steering by hand (`wheel_hand`): in a vehicle, the right grip takes hold of the wheel
//! and the hand turns it. The wheel is taken to be a circle before the player: its middle on the
//! line the head looks along, and the hand on its rim (at the side, or on the upper part when
//! nearer the middle). Let go of, it is the stick's again.
//!
//! (0.5.63) And with both hands (`wheel_two_hands`, mod 0.9.192): in a car the left grip takes the
//! wheel too, if it closes where the wheel is (the mod's word, `GAME_AT_WHEEL`); anywhere else it
//! is the gun's, as ever. With both on it the wheel turns as the line between them does. Either may
//! let go and take it again elsewhere (hand over hand) while the other holds it: it stays turned.
//!
//! The game itself turns the drawn wheel, and the hands on it.

use std::time::{Duration, Instant};

/// The least the rim is from the middle (m).
const RIM_M: f32 = 0.17;
/// Nearer the middle than this (m) the hand says nothing about the turn.
const HUB_M: f32 = 0.05;
/// Nearer each other than this (m) the line between the hands says nothing either.
const APART_M: f32 = 0.10;
/// The turn that is the stick's whole push, and what is let pass as still (degrees).
const FULL_DEG: f32 = 80.0;
const STILL_DEG: f32 = 3.0;
/// The grip closes and opens.
const CLOSED: f32 = 0.6;
const OPEN: f32 = 0.4;
/// Whose the left grip is (the wheel's or the gun's) is settled from here on, before the mod takes
/// it for closed (0.6, holster.rs).
const SETTLED: f32 = 0.5;
/// Away from the wheel this long with the hands closed (a menu, a pause), it is straight again.
const STRAIGHT_AFTER: Duration = Duration::from_secs(10);
/// The buzz in a hand that takes hold.
const BUZZ: f32 = 0.35;
const BUZZ_FOR: Duration = Duration::from_millis(45);

/// What one headset frame says (hands: left, right).
#[derive(Clone, Copy, Default)]
pub(crate) struct Seen {
    /// The player drives and `wheel_hand` is on.
    pub driving: bool,
    /// The left hand is at the wheel of a car, and may take it.
    pub left_there: bool,
    /// The head: its place and its forward (x, z).
    pub head: Option<([f32; 3], [f32; 2])>,
    pub hands: [Option<[f32; 3]>; 2],
    pub grips: [f32; 2],
}

/// The wheel is held: the stick's push it stands for, and the hands on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Steer {
    pub push: i16,
    pub hands: [bool; 2],
}

/// Whose the closed left grip is.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Left {
    #[default]
    Open,
    Wheel,
    Other,
}

#[derive(Clone, Copy, Debug)]
struct Held {
    /// The middle of the wheel (OpenXR LOCAL, m) and the way to the right, level.
    middle: [f32; 3],
    right: [f32; 2],
    /// The hands on it, and where each was last on the rim (radians, clockwise from the top).
    on: [bool; 2],
    at: [Option<f32>; 2],
    /// The way from the left hand to the right one, when both were last seen on it.
    line: Option<f32>,
    /// How far it has turned since the first hand took hold (radians, clockwise).
    turned: f32,
}

#[derive(Default)]
pub(crate) struct Wheel {
    held: Option<Held>,
    closed: [bool; 2],
    left: Left,
    /// Since when the player does not drive, the hands still closed on the wheel.
    away: Option<Instant>,
    buzz: [Option<Instant>; 2],
}

/// `a` as an angle from -pi to pi.
fn wrap(a: f32) -> f32 {
    use std::f32::consts::{PI, TAU};
    (a + PI).rem_euclid(TAU) - PI
}

impl Held {
    /// A hand from the middle: to the right, up.
    fn on_rim(&self, hand: [f32; 3]) -> [f32; 2] {
        let d = [hand[0] - self.middle[0], hand[2] - self.middle[2]];
        [
            d[0] * self.right[0] + d[1] * self.right[1],
            hand[1] - self.middle[1],
        ]
    }

    /// The second hand takes hold: better known now, the wheel lies along the two hands, its middle
    /// as far from the one as from the other.
    fn both(&mut self, l: [f32; 3], r: [f32; 3]) {
        self.at = [None; 2];
        self.line = None;
        let d = [r[0] - l[0], r[2] - l[2]];
        let n = d[0].hypot(d[1]);
        // Not from hands one above the other, or crossed.
        if n > 0.15 && (d[0] * self.right[0] + d[1] * self.right[1]) / n > 0.5 {
            self.right = [d[0] / n, d[1] / n];
        }
        let (a, b) = (self.on_rim(l), self.on_rim(r));
        let d = [b[0] - a[0], b[1] - a[1]];
        let n = d[0].hypot(d[1]);
        if n > APART_M {
            // From where the middle was, along the line of the hands.
            let half = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let k = (half[0] * d[0] + half[1] * d[1]) / (n * n);
            self.middle[0] += self.right[0] * d[0] * k;
            self.middle[1] += d[1] * k;
            self.middle[2] += self.right[1] * d[0] * k;
        }
    }

    /// A hand takes hold or lets go: what the wheel was turned past its end is forgotten, or hand
    /// over hand it would wind up and have to be unwound.
    fn unwind(&mut self) {
        let end = FULL_DEG.to_radians();
        self.turned = self.turned.clamp(-end, end);
    }

    /// The hands moved: the wheel with them.
    fn turn(&mut self, hands: [Option<[f32; 3]>; 2]) {
        let seen = [0, 1].map(|k| hands[k].filter(|_| self.on[k]).map(|h| self.on_rim(h)));
        // Clockwise as the player sees it, from the top.
        let now = seen.map(|p| {
            p.filter(|p| p[0].hypot(p[1]) > HUB_M)
                .map(|[x, y]| x.atan2(y))
        });
        let line = match seen {
            [Some(l), Some(r)] => Some([r[0] - l[0], r[1] - l[1]])
                .filter(|d| d[0].hypot(d[1]) > APART_M)
                .map(|[x, y]| x.atan2(y)),
            _ => None,
        };
        let moved = [0, 1].map(|k| Some(wrap(now[k]? - self.at[k]?)));
        let by = match (line, self.line, moved) {
            (Some(a), Some(b), _) => Some(wrap(a - b)),
            (_, _, [Some(l), Some(r)]) => Some((l + r) / 2.0),
            (_, _, [l, r]) => l.or(r),
        };
        self.turned += by.unwrap_or(0.0);
        for k in 0..2 {
            // A hand not seen for a moment catches up later, unless the other turned the wheel
            // meanwhile.
            if now[k].is_some() || by.is_some() {
                self.at[k] = now[k];
            }
        }
        self.line = line;
    }
}

impl Wheel {
    /// One headset frame. The stick's push the wheel stands for while a hand holds it.
    pub(crate) fn step(&mut self, seen: &Seen, at: Instant) -> Option<Steer> {
        let was = self.closed;
        for (k, c) in self.closed.iter_mut().enumerate() {
            *c = seen.grips[k] >= if was[k] { OPEN } else { CLOSED };
        }
        self.left = if self.left == Left::Open {
            match seen.grips[0] >= SETTLED {
                true if seen.driving && seen.left_there => Left::Wheel,
                true => Left::Other,
                false => Left::Open,
            }
        } else if seen.grips[0] < OPEN {
            Left::Open
        } else {
            self.left
        };
        let hands = seen
            .hands
            .map(|h| h.filter(|h| h.iter().all(|v| v.is_finite())));
        if let Some(h) = self.held.as_mut() {
            for k in 0..2 {
                if h.on[k] && !self.closed[k] {
                    h.on[k] = false;
                    h.at[k] = None;
                    h.line = None;
                    h.unwind();
                }
            }
            if h.on == [false; 2] {
                self.held = None;
            }
        }
        // A menu or a hitch in between: the closed hands have it again after that, as it was.
        if !seen.driving {
            let h = self.held.as_mut()?;
            (h.at, h.line) = ([None; 2], None);
            let since = *self.away.get_or_insert(at);
            if at.duration_since(since) > STRAIGHT_AFTER {
                h.turned = 0.0;
            }
            return None;
        }
        self.away = None;
        for k in [1, 0] {
            let may = k == 1 || self.left == Left::Wheel;
            if !self.closed[k] || was[k] || !may {
                continue;
            }
            match (self.held.as_mut(), hands[k]) {
                (Some(h), hand) => {
                    h.on[k] = true;
                    h.at[k] = None;
                    h.unwind();
                    if let (Some(_), Some(l), Some(r)) = (hand, hands[0], hands[1]) {
                        h.both(l, r);
                    }
                }
                (None, Some(hand)) => {
                    self.held = seen.head.and_then(|(at, f)| take(at, f, hand, k));
                }
                (None, None) => {}
            }
            if self.held.is_some() {
                self.buzz[k] = Some(at + BUZZ_FOR);
            }
        }
        let h = self.held.as_mut()?;
        h.turn(hands);
        Some(Steer {
            push: push(h.turned),
            hands: h.on,
        })
    }

    /// The left grip, closing or closed, is the wheel's: the mod is not to take the gun with it.
    pub(crate) fn left_is_wheels(&self) -> bool {
        self.left == Left::Wheel
    }

    /// The rumble of the two hands with the buzz of taking hold in it.
    pub(crate) fn with_buzz(&self, strength: [f32; 2], now: Instant) -> [f32; 2] {
        [0, 1].map(|k| match self.buzz[k] {
            Some(until) if now < until => strength[k].max(BUZZ),
            _ => strength[k],
        })
    }
}

/// The first hand (`k`) closes: where the wheel is.
fn take(head: [f32; 3], forward: [f32; 2], hand: [f32; 3], k: usize) -> Option<Held> {
    let n = forward[0].hypot(forward[1]);
    if !(n > 0.2) || !head.iter().all(|v| v.is_finite()) {
        return None;
    }
    let f = [forward[0] / n, forward[1] / n];
    // OpenXR: ahead is -Z, the right +X.
    let right = [-f[1], f[0]];
    let side = (hand[0] - head[0]) * right[0] + (hand[2] - head[2]) * right[1];
    let up = if side.abs() < RIM_M {
        (RIM_M * RIM_M - side * side).sqrt()
    } else {
        0.0
    };
    let middle = [
        hand[0] - right[0] * side,
        hand[1] - up,
        hand[2] - right[1] * side,
    ];
    let mut on = [false; 2];
    on[k] = true;
    Some(Held {
        middle,
        right,
        on,
        at: [None; 2],
        line: None,
        turned: 0.0,
    })
}

/// The turn (radians, clockwise) as the stick's push.
fn push(turned: f32) -> i16 {
    let deg = turned.to_degrees();
    let part = ((deg.abs() - STILL_DEG) / (FULL_DEG - STILL_DEG)).clamp(0.0, 1.0);
    (32767.0 * part * deg.signum()) as i16
}

#[cfg(test)]
mod tests {
    use super::*;

    const HEAD: Option<([f32; 3], [f32; 2])> = Some(([0.0, 1.2, 0.0], [0.0, -1.0]));

    /// A place on a wheel whose middle is at (0, 0.8, -0.4), clockwise from the top.
    fn rim(deg: f32, r: f32) -> Option<[f32; 3]> {
        let a = deg.to_radians();
        Some([r * a.sin(), 0.8 + r * a.cos(), -0.4])
    }

    /// The right hand alone, as before the left one could hold the wheel.
    fn right(
        w: &mut Wheel,
        driving: bool,
        head: Option<([f32; 3], [f32; 2])>,
        hand: Option<[f32; 3]>,
        grip: f32,
    ) -> Option<i16> {
        let seen = Seen {
            driving,
            left_there: false,
            head,
            hands: [None, hand],
            grips: [0.0, grip],
        };
        w.step(&seen, Instant::now()).map(|s| {
            assert_eq!(s.hands, [false, true]);
            s.push
        })
    }

    /// Both hands: each one's place on the rim (degrees), and which hold.
    fn both(w: &mut Wheel, deg: [f32; 2], on: [bool; 2]) -> Option<Steer> {
        let seen = Seen {
            driving: true,
            left_there: true,
            head: HEAD,
            hands: deg.map(|d| rim(d, 0.19)),
            grips: on.map(|g| if g { 1.0 } else { 0.0 }),
        };
        w.step(&seen, Instant::now())
    }

    fn near(s: Option<Steer>, deg: f32) {
        let (got, want) = (
            i32::from(s.unwrap().push),
            i32::from(push(deg.to_radians())),
        );
        assert!((got - want).abs() < 500, "{got} for {want} ({deg} degrees)");
    }

    #[test]
    fn the_hand_turns_the_wheel_both_ways_and_past_half_a_turn() {
        for r in [0.17, 0.22] {
            let w = &mut Wheel::default();
            assert_eq!(right(w, true, HEAD, rim(90.0, r), 0.0), None);
            assert_eq!(right(w, true, HEAD, rim(90.0, r), 1.0), Some(0));
            let half = right(w, true, HEAD, rim(131.5, r), 1.0).unwrap();
            assert!((half - 16383).abs() < 300, "{half}");
            assert_eq!(right(w, true, HEAD, rim(179.0, r), 1.0), Some(32767));
            assert_eq!(right(w, true, HEAD, rim(200.0, r), 1.0), Some(32767));
            assert!(right(w, true, HEAD, rim(91.0, r), 1.0).unwrap().abs() < 10);
            assert_eq!(right(w, true, HEAD, rim(5.0, r), 1.0), Some(-32767));
            // Let go of: the stick's again.
            assert_eq!(right(w, true, HEAD, rim(5.0, r), 0.1), None);
        }
    }

    #[test]
    fn taken_at_the_top_and_looking_to_a_side() {
        let w = &mut Wheel::default();
        // At the top of the wheel, a little to the right.
        let top = 0.8 + (0.17f32 * 0.17 - 0.05 * 0.05).sqrt();
        assert_eq!(right(w, true, HEAD, Some([0.05, top, -0.4]), 1.0), Some(0));
        assert!(right(w, true, HEAD, rim(60.0, 0.17), 1.0).unwrap() > 10000);
        // The player faces +X: the right is +Z.
        let w = &mut Wheel::default();
        let east = Some(([0.0, 1.2, 0.0], [1.0, 0.0]));
        assert_eq!(right(w, true, east, Some([0.4, 0.8, 0.2]), 1.0), Some(0));
        assert!(right(w, true, east, Some([0.4, 0.7, 0.17]), 1.0).unwrap() > 5000);
    }

    #[test]
    fn not_out_of_a_vehicle_nor_with_the_grip_closed_from_before() {
        let w = &mut Wheel::default();
        assert_eq!(right(w, false, HEAD, rim(90.0, 0.2), 1.0), None);
        // Getting in with the grip closed: only once it is closed anew.
        assert_eq!(right(w, true, HEAD, rim(90.0, 0.2), 1.0), None);
        assert_eq!(right(w, true, HEAD, None, 0.0), None);
        assert_eq!(right(w, true, HEAD, rim(90.0, 0.2), 1.0), Some(0));
        // The hand is lost for a moment.
        let on = right(w, true, HEAD, rim(130.0, 0.2), 1.0);
        assert_eq!(right(w, true, HEAD, None, 1.0), on);
    }

    #[test]
    fn both_hands_turn_it_and_hand_over_hand_it_stays_turned() {
        let w = &mut Wheel::default();
        assert_eq!(both(w, [-90.0, 90.0], [false; 2]), None);
        // At a quarter to three, taken at once.
        let on = both(w, [-90.0, 90.0], [true; 2]).unwrap();
        assert_eq!((on.push, on.hands), (0, [true; 2]));
        near(both(w, [-60.0, 120.0], [true; 2]), 30.0);
        // The left lets go, the right holds and turns on.
        let s = both(w, [-60.0, 120.0], [false, true]);
        near(s, 30.0);
        assert_eq!(s.unwrap().hands, [false, true]);
        near(both(w, [-90.0, 140.0], [false, true]), 50.0);
        // The left takes it again lower down; then the right lets go.
        near(both(w, [-90.0, 140.0], [true; 2]), 50.0);
        near(both(w, [-80.0, 150.0], [true; 2]), 60.0);
        near(both(w, [-80.0, 150.0], [true, false]), 60.0);
        // The left alone turns it back and past the middle.
        near(both(w, [-140.0, 90.0], [true, false]), 0.0);
        near(both(w, [-180.0, 90.0], [true, false]), -40.0);
        // Both off: the stick's.
        assert_eq!(both(w, [-180.0, 90.0], [false; 2]), None);
    }

    #[test]
    fn a_menu_in_between_leaves_it_in_the_hands() {
        let w = &mut Wheel::default();
        both(w, [-90.0, 90.0], [false; 2]);
        both(w, [-90.0, 90.0], [true; 2]);
        near(both(w, [-60.0, 120.0], [true; 2]), 30.0);
        let now = Instant::now();
        let mut seen = Seen {
            driving: false,
            left_there: false,
            head: HEAD,
            hands: [rim(-70.0, 0.19), rim(110.0, 0.19)],
            grips: [1.0; 2],
        };
        assert_eq!(w.step(&seen, now), None);
        assert!(w.left_is_wheels());
        seen.driving = true;
        let s = w.step(&seen, now);
        near(s, 30.0);
        assert_eq!(s.unwrap().hands, [true; 2]);
        // Opened meanwhile, it is let go of.
        seen.driving = false;
        w.step(&seen, now);
        seen.grips = [0.0; 2];
        w.step(&seen, now);
        (seen.driving, seen.left_there) = (true, true);
        seen.grips = [1.0; 2];
        assert_eq!(w.step(&seen, now).unwrap().push, 0);
        // And long away, straight.
        seen.hands = [rim(-40.0, 0.19), rim(140.0, 0.19)];
        near(w.step(&seen, now), 30.0);
        seen.driving = false;
        w.step(&seen, now);
        let later = now + STRAIGHT_AFTER + BUZZ_FOR;
        w.step(&seen, later);
        seen.driving = true;
        assert_eq!(w.step(&seen, later).unwrap().push, 0);
    }

    #[test]
    fn hand_over_hand_does_not_wind_it_up() {
        let w = &mut Wheel::default();
        both(w, [-90.0, 90.0], [false; 2]);
        both(w, [-90.0, 90.0], [true; 2]);
        for _ in 0..3 {
            // The right pulls down and lets go, the left holds meanwhile, the right takes it up.
            for d in [30.0, 60.0] {
                both(w, [d - 90.0, d + 90.0], [true; 2]);
            }
            both(w, [-30.0, 90.0], [true, false]);
            both(w, [-30.0, 90.0], [true; 2]);
            both(w, [-90.0, 90.0], [false, true]);
            both(w, [-90.0, 90.0], [true; 2]);
        }
        assert_eq!(both(w, [-90.0, 90.0], [true; 2]).unwrap().push, 32767);
        // Straightened by as much as the whole turn, not by three times that.
        both(w, [-130.0, 50.0], [true; 2]);
        near(both(w, [-170.0, 10.0], [true; 2]), 0.0);
    }

    #[test]
    fn at_ten_to_two_they_turn_it_as_much_as_they_move() {
        // How high the middle is stays a guess there; the line between the hands needs none.
        let w = &mut Wheel::default();
        both(w, [-60.0, 60.0], [false; 2]);
        both(w, [-60.0, 60.0], [true; 2]);
        for turned in [10.0, 45.0, 70.0, 20.0, -40.0, 0.0] {
            near(both(w, [turned - 60.0, turned + 60.0], [true; 2]), turned);
        }
    }

    #[test]
    fn both_hands_carried_along_together_turn_nothing() {
        let w = &mut Wheel::default();
        both(w, [-90.0, 90.0], [false; 2]);
        both(w, [-90.0, 90.0], [true; 2]);
        let shift = |h: Option<[f32; 3]>| h.map(|[x, y, z]| [x + 0.06, y - 0.08, z]);
        let seen = Seen {
            driving: true,
            left_there: true,
            head: HEAD,
            hands: [shift(rim(-90.0, 0.19)), shift(rim(90.0, 0.19))],
            grips: [1.0; 2],
        };
        assert_eq!(w.step(&seen, Instant::now()).unwrap().push, 0);
    }

    #[test]
    fn the_left_grip_away_from_the_wheel_is_the_guns() {
        let w = &mut Wheel::default();
        let mut seen = Seen {
            driving: true,
            left_there: false,
            head: HEAD,
            hands: [rim(-90.0, 0.19), rim(90.0, 0.19)],
            grips: [1.0, 0.0],
        };
        let now = Instant::now();
        assert_eq!(w.step(&seen, now), None);
        assert!(!w.left_is_wheels());
        // Brought to the wheel closed, it goes on being the gun's.
        seen.left_there = true;
        assert_eq!(w.step(&seen, now), None);
        assert!(!w.left_is_wheels());
        // Opened there and closed: the wheel's, from before the mod would take it for closed.
        seen.grips[0] = 0.2;
        w.step(&seen, now);
        seen.grips[0] = 0.55;
        assert_eq!(w.step(&seen, now), None);
        assert!(w.left_is_wheels());
        seen.grips[0] = 0.9;
        assert_eq!(w.step(&seen, now).unwrap().hands, [true, false]);
        assert_eq!(w.with_buzz([0.0; 2], now), [BUZZ, 0.0]);
        assert_eq!(w.with_buzz([0.0; 2], now + BUZZ_FOR), [0.0; 2]);
        // Pulled away closed it still holds it; not driving the grip stays kept until open.
        seen.left_there = false;
        assert!(w.step(&seen, now).is_some());
        seen.driving = false;
        assert_eq!(w.step(&seen, now), None);
        assert!(w.left_is_wheels());
        seen.grips[0] = 0.3;
        w.step(&seen, now);
        assert!(!w.left_is_wheels());
    }

    #[test]
    fn a_hand_not_seen_for_a_moment() {
        let w = &mut Wheel::default();
        both(w, [-90.0, 90.0], [false; 2]);
        both(w, [-90.0, 90.0], [true; 2]);
        let step = |w: &mut Wheel, l: Option<f32>, r: f32| {
            let seen = Seen {
                driving: true,
                left_there: true,
                head: HEAD,
                hands: [l.and_then(|d| rim(d, 0.19)), rim(r, 0.19)],
                grips: [1.0; 2],
            };
            w.step(&seen, Instant::now())
        };
        // The right one goes on alone; the left one back, nothing is counted twice.
        near(step(w, None, 110.0), 20.0);
        near(step(w, None, 130.0), 40.0);
        near(step(w, Some(-50.0), 130.0), 40.0);
        near(step(w, Some(-40.0), 140.0), 50.0);
    }

    #[test]
    fn the_second_hand_finds_the_middle() {
        // The first hand closes with the head turned to a side: the middle is taken wrong; with
        // the second one it is right, and either hand alone turns the wheel as much as it moves.
        let w = &mut Wheel::default();
        let mut seen = Seen {
            driving: true,
            left_there: true,
            head: Some(([0.0, 1.2, 0.0], [0.5, -0.87])),
            hands: [rim(-90.0, 0.19), rim(90.0, 0.19)],
            grips: [0.0, 1.0],
        };
        let now = Instant::now();
        w.step(&seen, now);
        seen.grips[0] = 1.0;
        w.step(&seen, now);
        let h = w.held.unwrap();
        assert!(h.right[1].abs() < 1e-3, "{:?}", h.right);
        seen.grips[1] = 0.0;
        w.step(&seen, now);
        seen.hands[0] = rim(-60.0, 0.19);
        assert!(w.step(&seen, now).unwrap().push > 5000);
    }
}
