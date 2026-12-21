// Shared expressions for the simulator and the Verus checks.
macro_rules! shift_history {
    ($prior:expr, $gap:expr, $fill:expr) => {{
        if $gap >= 64 {
            $fill
        } else {
            (($prior ^ $fill) << $gap) ^ $fill
        }
    }};
}

macro_rules! delivery_slot {
    ($time:expr, $delay:expr, $mask:expr) => {
        $time.wrapping_add($delay) & $mask
    };
}

macro_rules! toggle_input {
    ($input:expr, $bits:expr) => {
        ($input | 16u8) ^ ($bits & 15u8)
    };
}
