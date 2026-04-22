/*---------------------------------------------------------------------------
 *
 *  ExaDiS
 *
 *  Compute the elastic displacement field due to an infinite straight
 *  dislocation line in a periodic simulation box.
 *
 *  Dislocation setup:
 *    - Line direction: z-axis
 *    - Burgers vector: b = (b, 0, 0)  (edge dislocation)
 *    - Dislocation placed at box center (Lbox/2, Lbox/2)
 *    - PBC in all directions
 *
 *  Output: x y z ux uy uz  (on a regular grid)
 *
 *-------------------------------------------------------------------------*/

#include "disp_field.h"
#include "functions.h"

using namespace ExaDiS;
using namespace ExaDiS::tools;

/*---------------------------------------------------------------------------
 *
 *    Function:     make_infinite_dislocation
 *                  Creates a simulation box with a single infinite straight
 *                  dislocation line along the z-axis.
 *
 *                  With PBC in z, the segment wraps around the box and
 *                  effectively represents an infinite dislocation line.
 *
 *-------------------------------------------------------------------------*/
SerialDisNet* make_infinite_dislocation(double Lbox, Vec3 b)
{
    SerialDisNet* net = new SerialDisNet(Lbox);

    // 三方向均施加周期边界条件
    net->cell.xpbc = PBC_BOUND;
    net->cell.ypbc = PBC_BOUND;
    net->cell.zpbc = PBC_BOUND;

    // 位错线沿 z 轴，放在盒子中心的 xy 位置
    double cx = Lbox / 2.0;
    double cy = Lbox / 2.0;

    Vec3 p1(cx, cy, 0.0);
    Vec3 p2(cx, cy, Lbox);

    // 滑移面法向量 = b × t，t = (0,0,1)
    Vec3 t(0.0, 0.0, 1.0);
    Vec3 plane_normal = cross(b, t).normalized();

    int n1 = net->add_node(p1, UNCONSTRAINED);
    int n2 = net->add_node(p2, UNCONSTRAINED);
    net->add_seg(n1, n2, b, plane_normal);

    return net;
}

/*---------------------------------------------------------------------------
 *
 *    Function:     write_output
 *
 *-------------------------------------------------------------------------*/
void write_output(Cell& cell, std::vector<int> N,
                  std::vector<Vec3>& gridval, std::string filename)
{
    FILE* fp = fopen(filename.c_str(), "w");
    if (fp == NULL)
        ExaDiS_fatal("Error: cannot open output file %s\n", filename.c_str());
    printf("Writing file: %s\n", filename.c_str());

    fprintf(fp, "# Ngrid = %d %d %d\n", N[0], N[1], N[2]);
    fprintf(fp, "# x y z ux uy uz\n");

    int idx = 0;
    for (int kx = 0; kx < N[0]; kx++) {
        for (int ky = 0; ky < N[1]; ky++) {
            for (int kz = 0; kz < N[2]; kz++) {
                Vec3 s(1.0*(kx+0.5)/N[0], 1.0*(ky+0.5)/N[1], 1.0*(kz+0.5)/N[2]);
                Vec3 p = cell.real_position(s);
                Vec3& u = gridval[idx++];
                fprintf(fp, "%e %e %e %e %e %e\n",
                        p.x, p.y, p.z, u.x, u.y, u.z);
            }
        }
    }

    fclose(fp);
}

/*---------------------------------------------------------------------------
 *
 *    Function:     main
 *
 *-------------------------------------------------------------------------*/
int main(int argc, char* argv[])
{
    ExaDiS::Initialize init(argc, argv);

    printf("----------------------------------------------------\n");
    printf("ExaDiS compute displacement field\n");
    printf("----------------------------------------------------\n");

    // 模拟参数
    double burgmag = 2.5e-10;              // Burgers 矢量物理大小（m），典型金属值
    double Lbox = 5e-6 / burgmag;         // 5 μm，换算成 b 为单位 = 20000 b
    double bmag = 1.0;                     // Burgers 矢量大小（b 单位，= 1）
    double NU   = 0.3;                     // 泊松比
    double a    = 1.0;                     // 核正则化参数（b 单位）
    int    Ng   = 32;                      // 每方向网格点数
    int    Nim  = 1;                       // 周期像数量
    std::string outname = "displacement_field.dat";

    printf("Box size: %.1f um (= %.0f b, b = %.2e m)\n", 5.0, Lbox, burgmag);

    // Burgers 矢量沿 x 方向（刃型位错）
    Vec3 b(bmag, 0.0, 0.0);

    // 构建位错网络
    SerialDisNet* net = make_infinite_dislocation(Lbox, b);
    printf("Network: %d nodes, %d segs\n", net->Nnodes_local, net->Nsegs_local);
    printf("Dislocation: edge, b = (%.1f, 0, 0), line along z\n", bmag);
    printf("Box: %.1f x %.1f x %.1f (PBC)\n", Lbox, Lbox, Lbox);

    DisNetManager* net_mngr = make_network_manager(net);
    DeviceDisNet*  d_net    = net_mngr->get_device_network();

    // 在网格上计算位移场
    std::vector<int> Ngrid = {Ng, Ng, Ng};
    std::vector<int> Nimg  = {Nim, Nim, Nim};

    printf("Computing displacement field on [%d x %d x %d] grid...\n",
           Ng, Ng, Ng);

    Kokkos::Timer timer;
    Kokkos::fence(); timer.reset();

    DispIso::Params params(NU, a);
    DispFieldGrid<DeviceDisNet> disp_field(d_net, params, Ngrid, Nimg);

    Kokkos::fence();
    printf("Compute time: %e sec\n", timer.seconds());

    // 把结果复制到 host vector
    std::vector<Vec3> gridval(Ng*Ng*Ng);
    int idx = 0;
    for (int kx = 0; kx < Ng; kx++)
        for (int ky = 0; ky < Ng; ky++)
            for (int kz = 0; kz < Ng; kz++)
                gridval[idx++] = disp_field.gridval(kx, ky, kz);

    write_output(net->cell, Ngrid, gridval, outname);

    exadis_delete(net_mngr);

    return 0;
}
