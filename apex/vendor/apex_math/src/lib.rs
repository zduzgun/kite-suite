//! Math used by the archived x86-64 Linux search. Windows reproduces the
//! returned binary64 values while Linux uses its normal system functions.
#[cfg(windows)]
mod coefficients;
#[cfg(windows)]
mod exponential;
#[cfg(windows)]
mod hyperbolic;
#[cfg(windows)]
mod inverse;
#[cfg(windows)]
mod trig;
#[cfg(windows)]
mod power;

pub trait ReferenceMath: Sized {
    fn reference_exp(self) -> Self;
    fn reference_ln(self) -> Self;
    fn reference_powf(self, power: Self) -> Self;
    fn reference_tanh(self) -> Self;
    fn reference_sin(self) -> Self;
    fn reference_cos(self) -> Self;
    fn reference_sin_cos(self) -> (Self, Self);
    fn reference_acos(self) -> Self;
    fn reference_atan2(self, x: Self) -> Self;
}

macro_rules! math_method {
    ($name:ident, $native:ident, $module:ident::$function:ident, $result:ty $(, $arg:ident)*) => {
        #[inline]
        fn $name(self, $($arg: f64),*) -> $result {
            #[cfg(not(windows))]
            { self.$native($($arg),*) }
            #[cfg(windows)]
            {
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable="fma")]
                    unsafe fn accelerated(value: f64, $($arg: f64),*) -> $result {
                        $module::$function(value, $($arg),*)
                    }
                    if std::is_x86_feature_detected!("fma") {
                        // Detection also checks that the OS saves AVX state.
                        return unsafe { accelerated(self, $($arg),*) };
                    }
                }
                $module::$function(self, $($arg),*)
            }
        }
    };
}
impl ReferenceMath for f64 {
    math_method!(reference_exp, exp, exponential::exp, f64);
    math_method!(reference_ln, ln, exponential::log, f64);
    math_method!(reference_powf, powf, power::pow, f64, x);
    math_method!(reference_tanh, tanh, hyperbolic::tanh, f64);
    math_method!(reference_sin, sin, trig::sin, f64);
    math_method!(reference_cos, cos, trig::cos, f64);
    math_method!(reference_sin_cos, sin_cos, trig::sin_cos, (f64, f64));
    math_method!(reference_acos, acos, inverse::acos, f64);
    math_method!(reference_atan2, atan2, inverse::atan2, f64, x);
}

/// KITE3's starting poses and grid search use one reference rounding path.
/// Keep the two Linux libc calls separate across ThinLTO so libc sincos
/// dispatch cannot change the initial walkers across Linux installations.
pub fn kite3_sin_cos(angle: f64) -> (f64, f64) {
    #[cfg(target_os = "linux")]
    {
        (separate_sin(angle), separate_cos(angle))
    }
    #[cfg(not(target_os = "linux"))]
    {
        angle.reference_sin_cos()
    }
}

#[cfg(target_os = "linux")]
#[inline(never)]
fn separate_sin(angle: f64) -> f64 {
    angle.sin()
}

#[cfg(target_os = "linux")]
#[inline(never)]
fn separate_cos(angle: f64) -> f64 {
    angle.cos()
}
