/*---------------------------------------------------------------------------
 *
 *  ExaDiS
 *
 *  This file implements functions to compute displacement gradient fields
 *  due to dislocations.
 *
 *  Nicolas Bertin
 *  bertin1@llnl.gov
 *
 *-------------------------------------------------------------------------*/

#pragma once
#ifndef EXADIS_DISPGRAD_FIELD_H
#define EXADIS_DISPGRAD_FIELD_H

#include "system.h"
#include "fields.h"

namespace ExaDiS { namespace tools {

/*---------------------------------------------------------------------------
 *
 *      Function:     DispGradientDueToSeg
 *      Description:  Compute the displacement gradient due to a single
 *                    dislocation segment at a given field point.
 * 					  Coordinate-independant expression.
 * 					  See Bertin and Cai, CMS, 2018.
 *
 *-------------------------------------------------------------------------*/
KOKKOS_INLINE_FUNCTION
Mat33 DispGradientDueToSeg(const Vec3& p, const Vec3& p1, const Vec3& p2, 
                           const Vec3& b, double a, double NU)
{
    int    i, j, k;
    double  t[3], d[3];
    double  L2, Linv;
    double  Rx, Ry, Rz;
    double  Rdt, Rdtx, Rdty, Rdtz;
    double  p0x, p0y, p0z;
    double  s1, s2, a2, d2, da2, da2inv;
    double  Ra1, Ra2, Ra1inv, Ra1inv3, Ra2inv, Ra2inv3;
    double  J03, J05, J13, J15, J25, J35;
    double  A, Ab[3][3][3];
    double  U1[3][3], U2[3][3], U3[3][3];
    double  m8pi, m8pinu;

    Mat33 dudx = Mat33().zero();  #计算位移梯度的函数，输入参数为场点坐标p，线段起点坐标p1，线段终点坐标p2，位错Burgers矢量b，核心宽度a和泊松比NU。输出为一个3x3的矩阵dudx，表示位移梯度。

    t[0] = p2.x - p1.x;
    t[1] = p2.y - p1.y;
    t[2] = p2.z - p1.z;9+

    L2 = t[0]*t[0] + t[1]*t[1] + t[2]*t[2];
    if (L2 < 1.0e-20) return dudx;
    Linv = 1.0/sqrt(L2);

    t[0] *= Linv;
    t[1] *= Linv;
    t[2] *= Linv;   #计算线段p1到p2的单位切向量t，并检查p1和p2是否重合，再单位化

    Rx = p.x - p1.x;
    Ry = p.y - p1.y;
    Rz = p.z - p1.z;   #计算点p相对于p1的位置

    Rdt = Rx*t[0] + Ry*t[1] + Rz*t[2];   #向量R再单位向量t上的投影Rdt，表示点p到线段分析的分量
    Rdtx = Rdt*t[0];
    Rdty = Rdt*t[1];
    Rdtz = Rdt*t[2];

    p0x = p1.x + Rdtx;
    p0y = p1.y + Rdty;
    p0z = p1.z + Rdtz;    #计算投影点p0坐标

    d[0] = Rx - Rdtx;
    d[1] = Ry - Rdty;
    d[2] = Rz - Rdtz;    #计算点p到投影点的偏差向量d

    s1 = (p1.x - p0x)*t[0] + (p1.y - p0y)*t[1] + (p1.z - p0z)*t[2];
    s2 = (p2.x - p0x)*t[0] + (p2.y - p0y)*t[1] + (p2.z - p0z)*t[2];     //分别表示投影点 p0 到线段起点 p1 和终点 p2 的投影长度。

    a2 = a*a;
    d2 = d[0]*d[0] + d[1]*d[1] + d[2]*d[2];   //计算偏差向量的平方长度
    da2 = d2 + a2;    //计算总的平方和，用于描述点 p 和线段的影响结合的距离特性。
    da2inv = 1.0/da2;
    Ra1 = sqrt(s1*s1 + da2);  //计算从投影点 p0 到线段起点 p1 的距离，考虑了 da2 的影响。Ra1 是一个修正后的距离，表示 p0 到 p1 的有效距离。
    Ra2 = sqrt(s2*s2 + da2);
    Ra1inv = 1.0/Ra1;
    Ra1inv3 = Ra1inv*Ra1inv*Ra1inv;
    Ra2inv = 1.0/Ra2;
    Ra2inv3 = Ra2inv*Ra2inv*Ra2inv;

    J03 = da2inv*(s2*Ra2inv - s1*Ra1inv);   //计算位移梯度表达式中的几个中间变量 J03, J13, J15, J25, J35，这些变量是根据线段的几何关系和点 p 的位置计算的，涉及到距离和投影长度的组合。
    J13 = -Ra2inv + Ra1inv;     
    J15 = -1.0/3.0*(Ra2inv3 - Ra1inv3);
    J25 = 1.0/3.0*da2inv*(s2*s2*s2*Ra2inv3 - s1*s1*s1*Ra1inv3);
    J05 = da2inv*(2.0*J25 + s2*Ra2inv3 - s1*Ra1inv3);
    J35 = 2.0*da2*J15 - s2*s2*Ra2inv3 + s1*s1*Ra1inv3;

    for (i = 0; i < 3; i++) {
          A = 3.0*a2*(d[i]*J05 - t[i]*J15) + 2.0*(d[i]*J03 - t[i]*J13);   //计算一个中间变量 A，这个变量是根据偏差向量 d、单位切向量 t 和之前计算的 J03, J05, J13, J15 等变量组合而成的。A 可能代表了位移梯度表达式中的一个重要系数，反映了点 p 与线段之间的几何关系和位错效应。
        for (j = 0; j < 3; j++) {
            for (k = 0; k < 3; k++) {
                Ab[i][j][k] = -A*t[j]*b[k];     //计算一个三维数组 Ab，其中每个元素 Ab[i][j][k] 是根据 A、t[j] 和 b[k] 计算的。这个数组可能用于后续的位移梯度计算，涉及到线段的几何特性和 Burgers 矢量的影响。
            }
        }
    }

    for (i = 0; i < 3; i++) {
        U1[i][0] = Ab[2][1][i] - Ab[1][2][i];
        U1[i][1] = Ab[0][2][i] - Ab[2][0][i];
        U1[i][2] = Ab[1][0][i] - Ab[0][1][i];
        U2[0][i] = Ab[i][2][1] - Ab[i][1][2];
        U2[1][i] = Ab[i][0][2] - Ab[i][2][0];
        U2[2][i] = Ab[i][1][0] - Ab[i][0][1];
    }   #

    double B111,B222,B333,B112,B113,B221,B223,B331,B332,B123;

    B111 = -3.0*d[0]*J03+3.0*t[0]*J13+3.0*d[0]*d[0]*d[0]*J05-9.0*(d[0]*d[0]*t[0])*J15
           +9.0*(d[0]*t[0]*t[0])*J25-3.0*t[0]*t[0]*t[0]*J35;

    B222 = -3.0*d[1]*J03+3.0*t[1]*J13+3.0*d[1]*d[1]*d[1]*J05-9.0*(d[1]*d[1]*t[1])*J15
           +9.0*(d[1]*t[1]*t[1])*J25-3.0*t[1]*t[1]*t[1]*J35;

    B333 = -3.0*d[2]*J03+3.0*t[2]*J13+3.0*d[2]*d[2]*d[2]*J05-9.0*(d[2]*d[2]*t[2])*J15
           +9.0*(d[2]*t[2]*t[2])*J25-3.0*t[2]*t[2]*t[2]*J35;

    B112 = -d[1]*J03+t[1]*J13+3.0*d[0]*d[0]*d[1]*J05
           -3.0*(d[0]*d[0]*t[1]+d[0]*t[0]*d[1]+t[0]*d[0]*d[1])*J15
           +3.0*(t[0]*t[0]*d[1]+t[0]*d[0]*t[1]+d[0]*t[0]*t[1])*J25
           -3.0*t[0]*t[0]*t[1]*J35;

    B113 = -d[2]*J03+t[2]*J13+3.0*d[0]*d[0]*d[2]*J05
           -3.0*(d[0]*d[0]*t[2]+d[0]*t[0]*d[2]+t[0]*d[0]*d[2])*J15
           +3.0*(t[0]*t[0]*d[2]+t[0]*d[0]*t[2]+d[0]*t[0]*t[2])*J25
           -3.0*t[0]*t[0]*t[2]*J35;

    B221 = -d[0]*J03+t[0]*J13+3.0*d[1]*d[1]*d[0]*J05
           -3.0*(d[1]*d[1]*t[0]+d[1]*t[1]*d[0]+t[1]*d[1]*d[0])*J15
           +3.0*(t[1]*t[1]*d[0]+t[1]*d[1]*t[0]+d[1]*t[1]*t[0])*J25
           -3.0*t[1]*t[1]*t[0]*J35;

    B223 = -d[2]*J03+t[2]*J13+3.0*d[1]*d[1]*d[2]*J05
           -3.0*(d[1]*d[1]*t[2]+d[1]*t[1]*d[2]+t[1]*d[1]*d[2])*J15
           +3.0*(t[1]*t[1]*d[2]+t[1]*d[1]*t[2]+d[1]*t[1]*t[2])*J25
           -3.0*t[1]*t[1]*t[2]*J35;

    B331 = -d[0]*J03+t[0]*J13+3.0*d[2]*d[2]*d[0]*J05
           -3.0*(d[2]*d[2]*t[0]+d[2]*t[2]*d[0]+t[2]*d[2]*d[0])*J15
           +3.0*(t[2]*t[2]*d[0]+t[2]*d[2]*t[0]+d[2]*t[2]*t[0])*J25
           -3.0*t[2]*t[2]*t[0]*J35;

    B332 = -d[1]*J03+t[1]*J13+3.0*d[2]*d[2]*d[1]*J05
           -3.0*(d[2]*d[2]*t[1]+d[2]*t[2]*d[1]+t[2]*d[2]*d[1])*J15
           +3.0*(t[2]*t[2]*d[1]+t[2]*d[2]*t[1]+d[2]*t[2]*t[1])*J25
           -3.0*t[2]*t[2]*t[1]*J35;

    B123 =  3.0*d[0]*d[1]*d[2]*J05
           -3.0*(d[0]*d[1]*t[2]+d[0]*t[1]*d[2]+t[0]*d[1]*d[2])*J15
           +3.0*(t[0]*t[1]*d[2]+t[0]*d[1]*t[2]+d[0]*t[1]*t[2])*J25
           -3.0*t[0]*t[1]*t[2]*J35;

    U3[0][0] = (B112*t[2]-B113*t[1])*b[0] + (B113*t[0]-B111*t[2])*b[1] + (B111*t[1]-B112*t[0])*b[2];
    U3[1][1] = (B222*t[2]-B223*t[1])*b[0] + (B223*t[0]-B221*t[2])*b[1] + (B221*t[1]-B222*t[0])*b[2];
    U3[2][2] = (B332*t[2]-B333*t[1])*b[0] + (B333*t[0]-B331*t[2])*b[1] + (B331*t[1]-B332*t[0])*b[2];
    U3[0][1] = (B221*t[2]-B123*t[1])*b[0] + (B123*t[0]-B112*t[2])*b[1] + (B112*t[1]-B221*t[0])*b[2];
    U3[0][2] = (B123*t[2]-B331*t[1])*b[0] + (B331*t[0]-B113*t[2])*b[1] + (B113*t[1]-B123*t[0])*b[2];
    U3[1][2] = (B223*t[2]-B332*t[1])*b[0] + (B332*t[0]-B123*t[2])*b[1] + (B123*t[1]-B223*t[0])*b[2];
    U3[1][0] = U3[0][1];
    U3[2][0] = U3[0][2];
    U3[2][1] = U3[1][2];

    m8pi = -0.125/M_PI;
    m8pinu = m8pi/(1.0-NU);
    for (i = 0; i < 3; i++)
        for (j = 0; j < 3; j++)
            dudx[i][j] = m8pi*(U1[i][j] + U2[i][j]) + m8pinu*U3[i][j];
            
    return dudx;
}

/*---------------------------------------------------------------------------
 *
 *    Struct:     DispGradIso
 *
 *-------------------------------------------------------------------------*/
struct DispGradIso {
    typedef Mat33 T_val;
    
    struct Params {
        double NU, a;
        Params() { NU = a = -1.0; }
        Params(double _NU, double _a) : NU(_NU), a(_a) {}
    };
    Params params;
    
    DispGradIso() {}
    DispGradIso(Params _params) {
        params = _params;    //构造函数，接受一个 Params 结构体作为参数，并将其赋值给成员变量 params。Params 结构体包含了计算位移梯度所需的参数，如泊松比 NU 和核心宽度 a。
        if (params.NU < 0.0 || params.a < 0.0)
            ExaDiS_fatal("Error: invalid DispGradIso() parameter values\n");
    }
    
    KOKKOS_INLINE_FUNCTION
    T_val field_seg_value(const Vec3& r1, const Vec3& r2, const Vec3& b, const Vec3& r) const {
        return DispGradientDueToSeg(r, r1, r2, b, params.a, params.NU);
    }
};

template<class N>
using DispGradFieldGrid = FieldGrid<DispGradIso, N>;

} } // namespace ExaDiS::tools

#endif
