/*---------------------------------------------------------------------------
 *
 *  ExaDiS
 *
 *  This file implements functions to compute displacement fields
 *  due to dislocations. Elastic terms (Term2 + Term3) are implemented
 *  analytically per segment. The solid angle term (Term1) is omitted,
 *  yielding a single-valued continuous field suitable for visualization.
 *
 *  Formula reference: Bertin and Cai, CMS, 2018.
 *
 *-------------------------------------------------------------------------*/

#pragma once
#ifndef EXADIS_DISP_FIELD_H
#define EXADIS_DISP_FIELD_H

#include "system.h"
#include "fields.h"

namespace ExaDiS { namespace tools {

/*---------------------------------------------------------------------------
 *
 *      Function:     DispDueToSeg
 *      Description:  Compute the elastic displacement due to a single
 *                    dislocation segment at a given field point.
 *                    Coordinate-independent expression.
 *
 *      Formula (elastic terms only, solid angle excluded):
 *
 *        u_m = Term2 + Term3
 *
 *        Term2 = -(b×t)_m / (8π) * [(2d²+3a²)*J03 + 2*(s1/Ra1 - s2/Ra2) + 2*J00]
 *
 *        Term3 = +1/(8π(1-ν)) * [(b×t)_m*J00 + b·(d×t)*(d_m*J03 - t_m*J13)]
 *
 *        where:
 *          J00 = ln(s2+Ra2) - ln(s1+Ra1)     (new, vs dispgrad)
 *          J03 = (s2/Ra2 - s1/Ra1) / da²
 *          J13 = 1/Ra1 - 1/Ra2
 *          Ra  = sqrt(s² + d² + a²)
 *
 *-------------------------------------------------------------------------*/
KOKKOS_INLINE_FUNCTION
Vec3 DispDueToSeg(const Vec3& p, const Vec3& p1, const Vec3& p2,
                  const Vec3& b, double a, double NU)
{
    double t[3], d[3];
    double L2, Linv;
    double Rx, Ry, Rz;
    double Rdt, Rdtx, Rdty, Rdtz;
    double p0x, p0y, p0z;
    double s1, s2, a2, d2, da2, da2inv;
    double Ra1, Ra2, Ra1inv, Ra2inv;
    double J03, J13, J00;
    double bxt[3], dxt[3];
    double bdxt, coeff2;
    double m8pi, m8pinu;

    Vec3 u = Vec3().zero();

    // 线段单位方向 t
    t[0] = p2.x - p1.x;
    t[1] = p2.y - p1.y;
    t[2] = p2.z - p1.z;

    L2 = t[0]*t[0] + t[1]*t[1] + t[2]*t[2];
    if (L2 < 1.0e-20) return u;
    Linv = 1.0/sqrt(L2);

    t[0] *= Linv; t[1] *= Linv; t[2] *= Linv;

    // 场点相对于 p1 的向量
    Rx = p.x - p1.x; Ry = p.y - p1.y; Rz = p.z - p1.z;

    // 投影到线段方向
    Rdt  = Rx*t[0] + Ry*t[1] + Rz*t[2];
    Rdtx = Rdt*t[0]; Rdty = Rdt*t[1]; Rdtz = Rdt*t[2];

    // 垂足 p0
    p0x = p1.x + Rdtx; p0y = p1.y + Rdty; p0z = p1.z + Rdtz;

    // 垂直分量 d = p - p0
    d[0] = Rx - Rdtx; d[1] = Ry - Rdty; d[2] = Rz - Rdtz;

    // 端点在局部坐标下的弧长 s1, s2
    s1 = (p1.x-p0x)*t[0] + (p1.y-p0y)*t[1] + (p1.z-p0z)*t[2];
    s2 = (p2.x-p0x)*t[0] + (p2.y-p0y)*t[1] + (p2.z-p0z)*t[2];

    a2  = a*a;
    d2  = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];
    da2 = d2 + a2;
    da2inv = 1.0/da2;

    Ra1 = sqrt(s1*s1 + da2); Ra2 = sqrt(s2*s2 + da2);
    Ra1inv = 1.0/Ra1; Ra2inv = 1.0/Ra2;

    // 积分核
    // J03 = ∫ Ra⁻³ ds = (s2/Ra2 - s1/Ra1) / da²
    J03 = da2inv*(s2*Ra2inv - s1*Ra1inv);
    // J13 = ∫ s·Ra⁻³ ds = 1/Ra1 - 1/Ra2
    J13 = Ra1inv - Ra2inv;
    // J00 = ∫ Ra⁻¹ ds = ln(s2+Ra2) - ln(s1+Ra1)
    J00 = log(s2 + Ra2) - log(s1 + Ra1);

    // b × t
    bxt[0] = b[1]*t[2] - b[2]*t[1];
    bxt[1] = b[2]*t[0] - b[0]*t[2];
    bxt[2] = b[0]*t[1] - b[1]*t[0];

    // d × t
    dxt[0] = d[1]*t[2] - d[2]*t[1];
    dxt[1] = d[2]*t[0] - d[0]*t[2];
    dxt[2] = d[0]*t[1] - d[1]*t[0];

    // b·(d×t)
    bdxt = b[0]*dxt[0] + b[1]*dxt[1] + b[2]*dxt[2];

    // Term 2 的标量系数
    coeff2 = (2.0*d2 + 3.0*a2)*J03 + 2.0*(s1*Ra1inv - s2*Ra2inv) + 2.0*J00;

    m8pi   = -0.125/M_PI;            // -1/(8π)
    m8pinu =  m8pi/(1.0-NU);         // -1/(8π(1-ν))

    for (int i = 0; i < 3; i++) {
        // Term2: -(b×t)_m / (8π) * coeff2  =  m8pi * coeff2 * bxt[i]
        u[i]  = m8pi * coeff2 * bxt[i];
        // Term3: +1/(8π(1-ν)) * [(b×t)_m*J00 + b·(d×t)*(d_m*J03 - t_m*J13)]
        //      = -m8pinu * [...]
        u[i] += -m8pinu * (bxt[i]*J00 + bdxt*(d[i]*J03 - t[i]*J13));
    }

    return u;
}

/*---------------------------------------------------------------------------
 *
 *    Struct:     DispIso
 *                Kernel wrapper for DispDueToSeg, compatible with
 *                FieldGrid / FieldPoints / field_point framework.
 *
 *-------------------------------------------------------------------------*/
struct DispIso {
    typedef Vec3 T_val;

    struct Params {
        double NU, a;
        Params() { NU = a = -1.0; }
        Params(double _NU, double _a) : NU(_NU), a(_a) {}
    };
    Params params;

    DispIso() {}
    DispIso(Params _params) {
        params = _params;
        if (params.NU < 0.0 || params.a < 0.0)
            ExaDiS_fatal("Error: invalid DispIso() parameter values\n");
    }

    KOKKOS_INLINE_FUNCTION
    T_val field_seg_value(const Vec3& r1, const Vec3& r2,
                          const Vec3& b, const Vec3& r) const {
        return DispDueToSeg(r, r1, r2, b, params.a, params.NU);
    }
};

// 在规则网格上计算位移场
template<class N>
using DispFieldGrid = FieldGrid<DispIso, N>;

// 在任意点列表上计算位移场
template<class N>
using DispFieldPoints = FieldPoints<DispIso, N>;

} } // namespace ExaDiS::tools

#endif
