//! Looking back with the right stick (`look_back`, 0.9.197), what a pad does with R3 held: the
//! game's own turns a camera that is not on screen in VR.
//!
//! - **In a vehicle**, the stick pulled back and held shows what is behind, at once, and ahead
//!   again when it is let go. Only the picture turns: the hands stay at the wheel and the body in
//!   its seat. In a car it is drawn from between the seats, where a driver leans to look back.
//! - **On foot**, a pull turns the player round, at once: half a turn of the view, with the body
//!   and the game's camera (under the view, as after getting out of a car) coming round behind it.
//!
//! The stick must come from its middle and go straight back: a push to a side that slips down is
//! the turn it was.

use core::sync::atomic::{AtomicBool, Ordering};

/// Pulled back this far (0 to 1) it counts ...
const PULL: f32 = 0.75;
/// ... with no more than this much to a side for each unit back (about 27 degrees) ...
const ASKEW: f32 = 0.5;
/// ... and it is let go nearer the middle than this.
const LET_GO: f32 = 0.45;
/// Both ways nearer the middle than this: the next pull counts.
const REARM: f32 = 0.30;

/// The body turns this fast (radians/s) while it comes round behind the view, for this long (us).
pub const BODY_RATE: f32 = 15.0;
pub const BODY_US: u64 = 600_000;

/// The left grip open: less than what the host takes for held.
pub const LEFT_OPEN: f32 = 0.35;

/// The picture goes no further to the car's middle than this (m).
const MIDDLE_MOST_M: f32 = 0.45;

static ON: AtomicBool = AtomicBool::new(true);

pub fn set_on(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// The stick's pull, from call to call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pull {
    armed: bool,
    held: bool,
}

impl Pull {
    pub const NEW: Self = Self {
        armed: false,
        held: false,
    };

    /// One call: the right stick (x to the right, y ahead; `None`: not known, or something else's
    /// now). Whether it is held back, and whether it has just been pulled.
    pub fn step(&mut self, stick: Option<[f32; 2]>) -> (bool, bool) {
        let Some([x, y]) = stick.filter(|s| s.iter().all(|v| v.is_finite())) else {
            // What was pulled before it was ours does not count.
            *self = Self::NEW;
            return (false, false);
        };
        if self.held {
            self.held = y <= -LET_GO;
            return (self.held, false);
        }
        if self.armed && y <= -PULL && x.abs() <= ASKEW * -y {
            *self = Self {
                armed: false,
                held: true,
            };
            return (true, true);
        }
        if x.abs() < REARM && y.abs() < REARM {
            self.armed = true;
        } else if x.abs() >= LET_GO && x.abs() > y.abs() {
            // Gone to a side first: a turn, wherever it goes from there.
            self.armed = false;
        }
        (false, false)
    }
}

/// How far to a side (m, to the right) the picture goes for the look back from a seat `from_middle`
/// to the right of the car's middle.
pub fn to_middle(from_middle: f32) -> f32 {
    if from_middle.is_finite() {
        (-from_middle).clamp(-MIDDLE_MOST_M, MIDDLE_MOST_M)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pull_from_the_middle_looks_back_until_it_is_let_go() {
        let mut p = Pull::NEW;
        // Held back from before: nothing until it has been in the middle.
        assert_eq!(p.step(Some([0.0, -1.0])), (false, false));
        assert_eq!(p.step(Some([0.0, 0.0])), (false, false));
        assert_eq!(p.step(Some([0.1, -0.5])), (false, false));
        assert_eq!(p.step(Some([0.2, -0.9])), (true, true));
        assert_eq!(p.step(Some([0.6, -0.6])), (true, false));
        assert_eq!(p.step(Some([0.0, -0.4])), (false, false));
        // Not again until the middle.
        assert_eq!(p.step(Some([0.0, -1.0])), (false, false));
        p.step(Some([0.0, 0.0]));
        assert_eq!(p.step(Some([0.0, -1.0])), (true, true));
        // Something else takes the stick: ahead at once.
        assert_eq!(p.step(None), (false, false));
        assert_eq!(p.step(Some([0.0, -1.0])), (false, false));
    }

    #[test]
    fn a_turn_that_slips_down_is_a_turn() {
        let mut p = Pull::NEW;
        p.step(Some([0.0, 0.0]));
        assert_eq!(p.step(Some([0.7, -0.7])), (false, false));
        assert_eq!(p.step(Some([0.95, -0.1])), (false, false));
        assert_eq!(p.step(Some([0.2, -0.95])), (false, false));
        p.step(Some([0.0, 0.0]));
        // Not a whole push either.
        p.step(Some([0.72, -0.1]));
        p.step(Some([0.6, -0.5]));
        assert_eq!(p.step(Some([0.3, -0.9])), (false, false));
        p.step(Some([0.0, 0.0]));
        assert_eq!(p.step(Some([f32::NAN, -1.0])), (false, false));
    }

    #[test]
    fn a_driver_looks_back_from_between_the_seats() {
        assert_eq!(to_middle(-0.38), 0.38);
        assert_eq!(to_middle(0.38), -0.38);
        // A bus's seat is further off; a motorbike's is in the middle.
        assert_eq!(to_middle(-1.1), MIDDLE_MOST_M);
        assert_eq!(to_middle(0.0), 0.0);
        assert_eq!(to_middle(f32::NAN), 0.0);
    }
}
