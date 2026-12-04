function [f, pwm, un, comp] = cf_legacy_actuator(thrust, roll, pitch, yaw, K, castOutputs)
% cf_legacy_actuator - per-motor force [N] for control outputs in controlModeLegacy.
%
% Port of the firmware chain (ha_extract/plant.py checks it against the compiled C):
%   power_distribution_quadrotor.c  powerDistributionLegacy  -> un   (int32 per motor)
%   motors.c                        motorsCompensateBatteryVoltage -> comp (int32)
%   power_distribution_quadrotor.c  powerDistributionCap     -> pwm  (uint16, idle thrust 0)
% then the platform's measured thrust curve VMOTOR2THRUST0..3 at the motor voltage
% K.vbat * pwm / 65535: a static actuator approximation (no motor lag).
%
% float arithmetic as in C (single); float -> integer conversions truncate toward zero.
% castOutputs: control_t.roll/pitch/yaw are int16_t, so C truncates the controller's values
% when it stores them; true applies that cast here (inputs that are already integers are
% unchanged).
s = @single;
if castOutputs
    roll = fix(roll); pitch = fix(pitch); yaw = fix(yaw);
end
% powerDistributionLegacy: int16_t r = control->roll / 2.0f; m1 = thrust - r + p + yaw; ...
r = fix(s(roll) / s(2));
p = fix(s(pitch) / s(2));
T = s(thrust); y = s(yaw);
un = fix(double([T - r + p + y; T - r - p - y; T + r - p + y; T + r + p - y]));
% batteryCompensation -> motorsCompensateBatteryVoltage (one supply voltage)
comp = zeros(4, 1);
v0 = s(K.V0); v1 = s(K.V1); v2 = s(K.V2); v3 = s(K.V3);
pp = -v2 / (s(3) * v3);
rr = v1 / (s(3) * v3);
for i = 1:4
    th = (s(un(i)) / s(65535)) * s(K.THRUST_MAX);
    if K.vbat < 2.0 || th < s(K.THRUST_MIN)
        comp(i) = 0;
    else
        q = pp * pp * pp + (v2 * v1 - s(3) * v3 * (v0 - th)) / (s(6) * v3 * v3);
        qrp = sqrt(q * q + (rr - pp * pp) * (rr - pp * pp) * (rr - pp * pp));
        mv = cbrt_(q + qrp) + cbrt_(q - qrp) + pp;
        comp(i) = fix(double(s(65535) * (mv / s(K.vbat))));
    end
end
% powerDistributionCap
highest = max([0; comp]);
reduction = max(0, highest - 65535);
pwm = max(0, comp - reduction);
% measured thrust curve (Bitcraze thrust stand) at the motor voltage
vm = K.vbat * pwm / 65535;
f = (pwm > 0) .* (K.V0 + K.V1 * vm + K.V2 * vm.^2 + K.V3 * vm.^3);
end

function y = cbrt_(x)
% cbrtf: the real cube root in single (the double result rounded to single)
y = single(nthroot(double(x), 3));
end
