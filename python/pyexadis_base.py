"""@package docstring

ExaDiS python interface

Implements base classes for use of ExaDiS functions/data structures within python

Nicolas Bertin
bertin1@llnl.gov
"""

import os, time
import numpy as np

from typing import Tuple
Tag = Tuple[int, int]

import pyexadis
try:
    # Try importing DisNetManager and DisNet_Base from OpenDiS
    from framework.disnet_manager import DisNetManager
    from framework.disnet_base import DisNet_Base
except ImportError:
    # Use dummy DisNetManager and DisNet_Base if OpenDiS is not available
    class DisNetManager:
        def __init__(self, disnet):
            self.disnet = disnet
        def get_disnet(self, disnet_type=None):
            if not disnet_type is None and disnet_type != ExaDisNet:
                raise TypeError(f"Cannot convert network using pyexadis_base.DisNetManager\n" \
                                f"Use: from framework.disnet_manager import DisNetManager")
            return self.disnet
        def export_data(self):
            return self.get_disnet().export_data()
        @property
        def cell(self):
            return self.disnet.cell
        def num_nodes(self):
            return self.disnet.num_nodes()
        def num_segments(self):
            return self.disnet.num_segments()
        def is_sane(self):
            return self.disnet.is_sane()
        def __repr__(self):
            return f"pyexadis_base.DisNetManager(num_nodes={self.num_nodes()}, " \
                   f"num_segments={self.num_segments()})"
    class DisNet_Base:
        pass

from enum import IntEnum
class NodeConstraints(IntEnum):
    UNCONSTRAINED = 0
    PINNED_NODE = 7

try:
    import matplotlib.pyplot as plt
except ImportError:
    print('Cannot import matplotlib')


class ExaDisNet(DisNet_Base):
    """ExaDisNet: wrapper class for exadis dislocation network
    Implements basic functions to manipulate the network
    """
    def __init__(self, *args):
        if len(args) == 3:
            cell, nodes, segs = args[0], args[1], args[2]
            self.net = pyexadis.ExaDisNet(cell=cell, nodes=nodes, segs=segs)
        elif len(args) == 1:
            self.net = args[0] # pyexadis.ExaDisNet object
        elif len(args) == 0:
            self.net = pyexadis.ExaDisNet()
        else:
            raise ValueError('Invalid number of arguments in ExaDisNet()')  #支持三种构造方式：1) ExaDisNet(cell, nodes, segs)，2) ExaDisNet(pyexadis.ExaDisNet)，3) ExaDisNet()空构造
        
    def read_paradis(self, datafile, verbose=True):
        self.net = pyexadis.read_paradis(datafile, verbose)
        return self
    read_data = read_paradis  #从文件读取网络数据，支持paradis格式（read_paradis）和通用格式（read_data，实际调用read_paradis）
        
    def write_data(self, datafile):
        self.net.write_data(datafile)
        
    def generate_prismatic_config(self, crystal, Lbox, num_loops, radius, maxseg=-1, Rorient=None, seed=1234, uniform=False):
        from pyexadis_utils import generate_prismatic_config
        G = generate_prismatic_config(crystal, Lbox, num_loops, radius, maxseg=maxseg,
                                      Rorient=Rorient, seed=seed, uniform=uniform)
        self.net = G.net
        return self  #调用外部工具函数生成位错网络配置，支持生成均匀分布的棱柱形环状位错（generate_prismatic_config）和随机分布的线状位错（generate_line_config）
        
    def generate_line_config(self, crystal, Lbox, num_lines, theta=None, maxseg=-1, Rorient=None, seed=-1, verbose=True):
        from pyexadis_utils import generate_line_config
        G = generate_line_config(crystal, Lbox, num_lines, theta=theta, maxseg=maxseg,
                                 Rorient=Rorient, seed=seed, verbose=verbose)
        self.net = G.net
        return self
    
    def import_data(self, data):  #从数据字典导入网络数据，数据字典包含晶胞信息（cell）和节点/线段信息（nodes/segs），并转换为pyexadis.ExaDisNet对象
        cell = data.get("cell")
        cell = pyexadis.Cell(h=cell.get("h"), origin=cell.get("origin"), is_periodic=cell.get("is_periodic"))
        nodes = data.get("nodes")
        nodes_array = np.hstack((nodes["tags"], nodes["positions"], nodes["constraints"]))
        segs = data.get("segs")
        segs_array = np.hstack((segs["nodeids"], segs["burgers"], segs["planes"]))
        self.net.import_data(cell=cell, nodes=nodes_array, segs=segs_array)
        return self
    
    def export_data(self):  #导出网络数据为字典格式，包含晶胞信息（cell）和节点/线段信息（nodes/segs），并转换为numpy数组格式，方便后续处理和分析
        cell = self.net.get_cell()
        cell = {"h": np.array(cell.h), "origin": np.array(cell.origin), "is_periodic": cell.is_periodic()}
        nodes = self.get_nodes_data()
        segs = self.get_segs_data()
        data = {"cell": cell, "nodes": nodes, "segs": segs}
        return data
    
    @property
    def cell(self):
        return self.net.get_cell()  #返回网络的晶胞信息，包括晶胞尺寸（h）、原点位置（origin）和周期性标志（is_periodic），以pyexadis.Cell对象的形式返回
    
    def num_nodes(self):
        return self.net.number_of_nodes()
    
    def num_segments(self):
        return self.net.number_of_segs()
        
    def is_sane(self):  #检查网络的合理性，确保网络结构没有错误或不一致的地方，例如检查节点和线段的连接关系、晶胞信息的正确性等，返回布尔值表示网络是否合理
        return self.net.is_sane()
    
    def get_nodes_data(self):
        nodes_array = np.array(self.net.get_nodes_array())
        if nodes_array.size == 0: nodes_array = np.empty((0,6))
        nodes_dict = {
            "tags": nodes_array[:,0:2].astype(int),
            "positions": nodes_array[:,2:5],
            "constraints": nodes_array[:,5:6].astype(int)
        }
        return nodes_dict  #返回网络的节点数据，包括节点标签（tags）、位置（positions）和约束条件（constraints），以字典形式返回，其中标签是一个二维整数数组，位置是一个三维浮点数组，约束条件是一个一维整数数组
    
    def get_tags(self):
        return self.get_nodes_data()["tags"]
    
    def get_positions(self):
        return self.get_nodes_data()["positions"]
    
    def get_forces(self):  #返回网络的节点力数据，以numpy数组形式返回，其中每行对应一个节点的力向量，包含三个分量（fx, fy, fz），如果没有力数据则返回一个空数组
        return np.array(self.net.get_forces())
        
    def get_velocities(self):  #返回网络的节点速度数据，以numpy数组形式返回，其中每行对应一个节点的速度向量，包含三个分量（vx, vy, vz），如果没有速度数据则返回一个空数组
        return np.array(self.net.get_velocities())
        
    def get_segs_data(self):
        segs_array = np.array(self.net.get_segs_array())
        if segs_array.size == 0: segs_array = np.empty((0,8))
        segs_dict = {
            "nodeids": segs_array[:,0:2].astype(int),
            "burgers": segs_array[:,2:5],
            "planes": segs_array[:,5:8]
        }
        return segs_dict
        
    def set_positions(self, pos):
        self.net.set_positions(pos)
    

def get_exadis_params(state):
    """get_exadis_params: helper function to get exadis global state object
    """
    params = pyexadis.Params(
        burgmag=state["burgmag"],
        mu=state["mu"],
        nu=state["nu"],
        a=state["a"],
        maxseg=state["maxseg"],
        minseg=state["minseg"] if "minseg" in state else -1.0
    )
    if "crystal" in state: params.crystalparams.set_crystal_type(state["crystal"])
    if "Rorient" in state: params.crystalparams.R = state["Rorient"]
    if "use_glide_planes" in state: params.crystalparams.use_glide_planes = state["use_glide_planes"]
    if "enforce_glide_planes" in state: params.crystalparams.enforce_glide_planes = state["enforce_glide_planes"]
    if "num_bcc_plane_families" in state: params.crystalparams.num_bcc_plane_families = state["num_bcc_plane_families"]
    if "rann" in state: params.rann = state["rann"]
    if "rtol" in state: params.rtol = state["rtol"]
    if "maxdt" in state: params.maxdt = state["maxdt"]
    if "nextdt" in state: params.nextdt = state["nextdt"]
    if "split3node" in state: params.split3node = state["split3node"]
    return params

def get_module_arg(module, kwargs, name, default=None):
    if default is None:
        val = kwargs.get(name)
        if val is None:
            raise KeyError('Argument %s is required for module %s' % (name, module))
    else:
        val = kwargs.get(name, default)
    return val

def get_exadis_force(force_module, state, params):
    if not isinstance(force_module, CalForce):
        force_python = CalForcePython(force_module, state)
        force = pyexadis.Force.ForcePython.make(params=params, force=force_python)
    else:
        force_python = None
        force = force_module.force
    return force, force_python

def get_exadis_mobility(mobility_module, state, params):
    if not isinstance(mobility_module, MobilityLaw):
        mobility_python = MobilityLawPython(mobility_module, state)
        mobility = pyexadis.make_mobility_python(params=params, mobility=mobility_python)
    else:
        mobility_python = None
        mobility = mobility_module.mobility
    return mobility, mobility_python
    

class CalForce:
    """CalForce: wrapper class for calculating forces on dislocation network
    """
    def __init__(self, state: dict, force_mode: str='LineTension', **kwargs) -> None:
        self.force_mode = force_mode
        self.params = get_exadis_params(state)  #从状态字典中获取ExaDiS的全局参数对象，包括位错模量（burgmag）、剪切模量（mu）、泊松比（nu）、晶格常数（a）等，以及一些计算相关的参数，如最大/最小线段长度（maxseg/minseg）、邻近距离（rann）和相对容差（rtol）等，这些参数将用于后续的力计算模块中
        self.mu = self.params.mu
        self.nu = self.params.nu
        Ec = kwargs.get('Ec', -1.0) #位错核心能量（Ec），如果在参数字典中没有提供，则默认为-1.0，表示使用ExaDiS的默认核心能量计算方法；如果提供了Ec值，则将其用于后续的力计算模块中，特别是在计算位错线张力和核心修正等方面会用到核心能量参数
        Ecore_junc_fact = kwargs.get('Ec_junc_fact', 1.0) #位错交叉结点的核心能量修正因子（Ecore_junc_fact），用于调整位错交叉结点处的核心能量，以考虑交叉结点对力计算的影响，默认为1.0，表示不进行修正；如果提供了不同的值，可以用来增强或减弱交叉结点处的核心能量，从而影响力计算结果，特别是在处理复杂网络结构时可能需要调整该参数以获得更准确的力计算结果
        coreparams = pyexadis.Force.CORE_SELF_PKEXT.Params(Ec, Ecore_junc_fact) #
        
        if self.force_mode in ['LineTension', 'LINE_TENSION_MODEL']:
            self.force = pyexadis.Force.LINE_TENSION_MODEL.make(params=self.params, coreparams=coreparams) #根据指定的力计算模式（force_mode）选择相应的力计算模型，并使用之前获取的全局参数（params）和核心能量参数（coreparams）来创建对应的力计算对象（self.force），例如如果force_mode是'LineTension'或'LINE_TENSION_MODEL'，则创建一个线张力模型的力计算对象；如果force_mode是'CUTOFF_MODEL'，则需要额外获取cutoff参数来创建一个截断模型的力计算对象；如果force_mode是'DDD_FFT_MODEL'或'SUBCYCLING_MODEL'，则需要获取网格尺寸（Ngrid）和晶胞信息（cell）来创建对应的力计算对象；如果force_mode是'GLOBAL_MODEL'，则需要获取一个包含多个力贡献的列表（force_list）来创建一个全局模型的力计算对象；如果force_mode不在上述选项中，则抛出一个错误提示未知的力计算模式
        
        elif self.force_mode == 'CUTOFF_MODEL':
            cutoff = get_module_arg('CalForce::'+self.force_mode, kwargs, 'cutoff')
            cutoffparams = pyexadis.Force.CUTOFF_MODEL.Params(coreparams=coreparams, cutoff=cutoff)
            self.force = pyexadis.Force.CUTOFF_MODEL.make(params=self.params, fparams=cutoffparams)
        
        elif self.force_mode == 'DDD_FFT_MODEL':
            Ngrid = get_module_arg('CalForce::'+self.force_mode, kwargs, 'Ngrid')
            if isinstance(Ngrid, int): Ngrid = 3*[Ngrid]
            cell = get_module_arg('CalForce::'+self.force_mode, kwargs, 'cell')
            if not isinstance(cell, pyexadis.Cell):
                cell = pyexadis.Cell(h=cell.h, origin=cell.origin, is_periodic=cell.is_periodic)
            dddfftparams = pyexadis.Force.DDD_FFT_MODEL.Params(coreparams=coreparams, Ngrid=Ngrid)
            self.force = pyexadis.Force.DDD_FFT_MODEL.make(params=self.params, fparams=dddfftparams, cell=cell)
            
        elif self.force_mode == 'SUBCYCLING_MODEL':
            Ngrid = get_module_arg('CalForce::'+self.force_mode, kwargs, 'Ngrid')
            if isinstance(Ngrid, int): Ngrid = 3*[Ngrid]
            cell = get_module_arg('CalForce::'+self.force_mode, kwargs, 'cell')
            if not isinstance(cell, pyexadis.Cell):
                cell = pyexadis.Cell(h=cell.h, origin=cell.origin, is_periodic=cell.is_periodic)
            drift = kwargs.get('drift', 0)
            flong_group0 = kwargs.get('flong_group0', 1)
            subcyclparams = pyexadis.Force.SUBCYCLING_MODEL.Params(coreparams=coreparams, Ngrid=Ngrid,
                                                                   drift=drift, flong_group0=flong_group0)
            self.force = pyexadis.Force.SUBCYCLING_MODEL.make(params=self.params, fparams=subcyclparams, cell=cell)
            
        elif self.force_mode == 'GLOBAL_MODEL':
            cell = get_module_arg('CalForce::'+self.force_mode, kwargs, 'cell')
            if not isinstance(cell, pyexadis.Cell):
                cell = pyexadis.Cell(h=cell.h, origin=cell.origin, is_periodic=cell.is_periodic)
            force_list = get_module_arg('CalForce::'+self.force_mode, kwargs, 'force_list')
            if len(force_list) == 0:
                raise ValueError("CalForce::GLOBAL_MODEL: empty list of forces")
            fparams = {}
            for key, val in force_list.items():
                if key in ['FORCE_LINE_TENSION', 'FORCE_CORE_SELF_PKEXT']:
                    fparams[key] = pyexadis.Force.CORE_SELF_PKEXT.Params(**val)
                elif key == 'FORCE_COREMD_SELF_PKEXT':
                    fparams[key] = pyexadis.Force.COREMD_SELF_PKEXT.Params(**val)
                elif key == 'FORCE_SEGSEG_ISO':
                    fparams[key] = pyexadis.Force.SEGSEG_ISO.Params(**val)
                elif key == 'FORCE_SEGSEG_ISO_FFT':
                    fparams[key] = pyexadis.Force.SEGSEG_ISO_FFT.Params(**val)
                elif key in ['FORCE_LONG_FFT_SHORT_ISO', 'FORCE_FFT']:
                    fparams[key] = pyexadis.Force.ForceFFT.Params(**val)
                elif key in ['FORCE_N2_ISO']:
                    fparams[key] = pyexadis.Force.BRUTE_FORCE_N2.Params(**val)
                else:
                    raise ValueError(f"CalForce::GLOBAL_MODEL: unknown force contribution '{key}'")
            self.force = pyexadis.Force.GLOBAL_MODEL.make(params=self.params, fparams=fparams, cell=cell)
            
        else:
            raise ValueError('Unknown force %s' % force_mode)
            
    def NodeForce(self, N: DisNetManager, state: dict, pre_compute=True) -> dict: #计算网络的节点力，并将结果存储在状态字典中，首先检查状态字典中是否包含外加应力（applied_stress），如果没有则抛出错误提示缺少必要的参数；然后获取网络对象G，并调用之前创建的力计算对象（self.force）的compute_force方法来计算节点力，传入网络对象、外加应力和预计算标志（pre_compute）等参数；最后将计算得到的节点力（f）和对应的节点标签（nodeforcetags）存储在状态字典中，并返回更新后的状态字典
        if not "applied_stress" in state: raise KeyError('No applied stress found for force calculation')
        applied_stress = state["applied_stress"]
        G = N.get_disnet(ExaDisNet)
        f = self.force.compute_force(G.net, applied_stress=applied_stress, pre_compute=pre_compute)
        state["nodeforces"] = np.array(f)
        state["nodeforcetags"] = G.get_tags()
        return state
    
    def PreCompute(self, N: DisNetManager, state: dict) -> dict: #预计算函数，用于在正式计算节点力之前进行一些必要的预处理，例如构建力计算所需的数据结构、进行FFT变换等，以提高后续节点力计算的效率，首先获取网络对象G，然后调用力计算对象（self.force）的pre_compute_force方法来执行预计算操作，传入网络对象作为参数；最后返回状态字典，预计算过程中可能会更新状态字典中的一些信息，例如存储预计算结果等，以供后续的节点力计算使用
        G = N.get_disnet(ExaDisNet)
        self.force.pre_compute_force(G.net)
        return state
    
    def OneNodeForce(self, N: DisNetManager, state: dict, tag: Tag, update_state=True) -> np.array: #计算网络中单个节点的力，首先检查状态字典中是否包含外加应力（applied_stress），如果没有则抛出错误提示缺少必要的参数；然后获取网络对象G，并根据提供的节点标签（tag）在网络中找到对应的节点索引；接着调用力计算对象（self.force）的compute_node_force方法来计算该节点的力，传入网络对象、节点索引和外加应力等参数；最后将计算得到的节点力（f）存储在状态字典中，如果update_state标志为True，则更新状态字典中的节点力信息；最后返回计算得到的节点力
        applied_stress = state["applied_stress"]
        G = N.get_disnet(ExaDisNet)
        # find node index
        tags = G.get_tags()
        ind = np.where((tags[:,0]==tag[0])&(tags[:,1]==tag[1]))[0]
        if ind.size != 1:
            raise ValueError("Cannot find node tag (%d,%d) in OneNodeForce" % tuple(tag))
        # compute node force
        f = self.force.compute_node_force(G.net, ind[0], applied_stress=applied_stress)
        f = np.array(f)
        # update force dictionary if needed
        if update_state:
            if "nodeforces" in state and "nodeforcetags" in state:
                nodeforcetags = state["nodeforcetags"]
                ind = np.where((nodeforcetags[:,0]==tag[0])&(nodeforcetags[:,1]==tag[1]))[0]
                if ind.size == 1:
                    state["nodeforces"][ind[0]] = f
                else:
                    state["nodeforces"] = np.vstack((state["nodeforces"], f))
                    state["nodeforcetags"] = np.vstack((state["nodeforcetags"], tag))
            else:
                state["nodeforces"] = np.array([f])
                state["nodeforcetags"] = np.array([tag])
        return f


class CalForcePython:
    """CalForcePython: wrapper class for python-based force object
    This allows to call arbitrary force python modules from within ExaDiS
    """
    def __init__(self, force_module, state):
        self.force = force_module
        self.state = state
        
    def NodeForce(self, net, pre_compute=True):
        N = DisNetManager(ExaDisNet(net))
        self.force.NodeForce(N, self.state, pre_compute)
        nodeforces = self.state["nodeforces"]
        nodetags = self.state["nodeforcetags"]
        net.set_forces(nodeforces, nodetags)
        
    def PreCompute(self, net):
        N = DisNetManager(ExaDisNet(net))
        self.force.PreCompute(N, self.state)
        
    def OneNodeForce(self, net, tag):
        N = DisNetManager(ExaDisNet(net))
        return self.force.OneNodeForce(N, self.state, tag)


class MobilityLaw:
    """MobilityLaw: wrapper class for mobility laws
    """
    def __init__(self, state: dict, mobility_law: str='SimpleGlide', **kwargs) -> None:
        self.mobility_law = mobility_law
        params = get_exadis_params(state)
        mobparams = kwargs

        # backward compatibility
        if mobility_law == 'SimpleGlide':
            mobility_law = 'GLIDE'
            if not kwargs: mobparams = {"Mglide": 1.0}
            if "mob" in mobparams: mobparams = {"Mglide": mobparams["mob"]}

        self.mobility = pyexadis.make_mobility(name=mobility_law, params=params, mobparams=mobparams)
        
    def Mobility(self, N: DisNetManager, state: dict) -> dict:
        G = N.get_disnet(ExaDisNet)
        if not "nodeforces" in state: raise KeyError('No nodal forces found for mobility calculation')
        f = state["nodeforces"]
        nodetags = state.get("nodeforcetags", np.empty((0,2)))
        if f.size == 0: f, nodetags = np.empty((0,3)), np.empty((0,2))
        v = pyexadis.compute_mobility(G.net, mobility=self.mobility, nodeforces=f, nodetags=nodetags)
        state["nodevels"] = np.array(v)
        state["nodeveltags"] = G.get_tags()
        return state
        
    def OneNodeMobility(self, N: DisNetManager, state: dict, tag: Tag, f: np.array, update_state=True) -> np.array:
        G = N.get_disnet(ExaDisNet)
        # find node index
        tags = G.get_tags()
        ind = np.where((tags[:,0]==tag[0])&(tags[:,1]==tag[1]))[0]
        if ind.size != 1:
            raise ValueError("Cannot find node tag (%d,%d) in OneNodeMobility" % tuple(tag))
        # compute node force
        v = pyexadis.compute_node_mobility(G.net, ind[0], mobility=self.mobility, fi=np.array(f))
        v = np.array(v)
        # update velocity dictionary if needed
        if update_state:
            if "nodevels" in state and "nodeveltags" in state:
                nodeveltags = state["nodeveltags"]
                ind = np.where((nodeveltags[:,0]==tag[0])&(nodeveltags[:,1]==tag[1]))[0]
                if ind.size == 1:
                    state["nodevels"][ind[0]] = v
                else:
                    state["nodevels"] = np.vstack((state["nodevels"], v))
                    state["nodeveltags"] = np.vstack((state["nodeveltags"], tag))
            else:
                state["nodevels"] = np.array([v])
                state["nodeveltags"] = np.array([tag])
        return f


class MobilityLawPython:
    """MobilityLawPython: wrapper class for python-based mobility object
    This allows to call arbitrary mobility python modules from within ExaDiS
    """
    def __init__(self, mobility_module, state):
        self.mobility = mobility_module
        self.non_linear = getattr(mobility_module, 'non_linear', False)
        self.state = state
        
    def Mobility(self, net):
        G = ExaDisNet(net)
        # we need to update the current state forces, as forces
        # may have only been updated internally within ExaDiS
        self.state["nodeforces"] = G.get_forces()
        self.state["nodeforcetags"] = G.get_tags()
        N = DisNetManager(G)
        self.mobility.Mobility(N, self.state)
        nodevels = self.state["nodevels"]
        nodetags = self.state["nodeveltags"]
        net.set_velocities(nodevels, nodetags)
        
    def OneNodeMobility(self, net, tag, f):
        N = DisNetManager(ExaDisNet(net))
        return self.mobility.OneNodeMobility(N, self.state, tag, np.array(f))


class TimeIntegration:
    """TimeIntegration: wrapper class for time-integrator
    """
    def __init__(self, state: dict, integrator: str='EulerForward',
                 dt: float=1e-8, **kwargs) -> None:
        self.integrator_type = integrator
        self.dt = dt
        params = get_exadis_params(state)
        self.force_python = None
        self.mobility_python = None

        self.Update_Functions = {
            'EulerForward': self.Update_EulerForward,
            'Trapezoid': self.Integrate,
            'RKF': self.Integrate,
            'Subcycling': self.Integrate,
        }
        
        if self.integrator_type != 'EulerForward':
            force_module = get_module_arg('TimeIntegration::'+self.integrator_type, kwargs, 'force')
            mobility_module = get_module_arg('TimeIntegration::'+self.integrator_type, kwargs, 'mobility')
        
        if self.integrator_type == 'EulerForward':
            self.params = params
        elif self.integrator_type == 'Trapezoid':
            multi = kwargs.get('multi', 0)
            
            if isinstance(force_module, CalForce):
                if force_module.force_mode == 'SUBCYCLING_MODEL':
                    raise ValueError('Force SUBCYCLING_MODEL can only be used with Subcycling integrator')
            force, self.force_python = get_exadis_force(force_module, state, params)
            mobility, self.mobility_python = get_exadis_mobility(mobility_module, state, params)
            
            if multi > 1:
                intparams = pyexadis.Integrator_Trapezoid_Multi_Params(multi)
                self.integrator = pyexadis.make_integrator_trapezoid_multi(params=params, intparams=intparams, 
                                                                           force=force, mobility=mobility)
            else:
                intparams = pyexadis.Integrator_Trapezoid_Params()
                self.integrator = pyexadis.make_integrator_trapezoid(params=params, intparams=intparams, 
                                                                     force=force, mobility=mobility)
        elif self.integrator_type == 'RKF':
            multi = kwargs.get('multi', 0)
            rtolth = kwargs.get('rtolth', 1.0)
            rtolrel = kwargs.get('rtolrel', 0.1)
            
            if isinstance(force_module, CalForce):
                if force_module.force_mode == 'SUBCYCLING_MODEL':
                    raise ValueError('Force SUBCYCLING_MODEL can only be used with Subcycling integrator')
            force, self.force_python = get_exadis_force(force_module, state, params)
            mobility, self.mobility_python = get_exadis_mobility(mobility_module, state, params)
            
            intparams = pyexadis.Integrator_RKF_Params(rtolth=rtolth, rtolrel=rtolrel)
            if multi > 1:
                mintparams = pyexadis.Integrator_RKF_Multi_Params(intparams, multi)
                self.integrator = pyexadis.make_integrator_rkf_multi(params=params, intparams=mintparams, 
                                                                     force=force, mobility=mobility)
            else:
                self.integrator = pyexadis.make_integrator_rkf(params=params, intparams=intparams, 
                                                               force=force, mobility=mobility)
        elif self.integrator_type == 'Subcycling':
            rgroups = get_module_arg('TimeIntegration::'+self.integrator_type, kwargs, 'rgroups')
            rtolth = kwargs.get('rtolth', 1.0)
            rtolrel = kwargs.get('rtolrel', 0.1)
            fstats = kwargs.get('fstats', "")
            
            if force_module.force_mode != 'SUBCYCLING_MODEL':
                raise ValueError('Force SUBCYCLING_MODEL must be used with Subcycling integrator')
            force = force_module.force
            mobility, self.mobility_python = get_exadis_mobility(mobility_module, state, params)
            
            intparams = pyexadis.Integrator_Subcycling_Params(rgroups, rtolth, rtolrel, fstats)
            self.integrator = pyexadis.make_integrator_subcycling(params=params, intparams=intparams, 
                                                                  force=force, mobility=mobility)
        else:
            raise ValueError('Unknown integrator %s' % integrator)
        
    def Update(self, N: DisNetManager, state: dict) -> None:
        G = N.get_disnet(ExaDisNet)
        self.Update_Functions[self.integrator_type](G, state)
        state["dt"] = self.dt
        t = state.get('time', 0.0)
        state["time"] = t + state["dt"]
        return state

    def Update_EulerForward(self, G: ExaDisNet, state: dict) -> None:
        if not "nodevels" in state: raise KeyError('No nodal velocities found for time-integration')
        v = state["nodevels"]
        nodetags = state.get("nodeveltags", np.empty((0,2)))
        if v.size == 0: v, nodetags = np.empty((0,3)), np.empty((0,2))
        self.dt = pyexadis.integrate_euler(G.net, params=self.params, dt=self.dt, nodevels=v, nodetags=nodetags)
        
    def Integrate(self, G: ExaDisNet, state: dict) -> None:
        if not "applied_stress" in state: raise KeyError('No applied stress found for time-integration')
        applied_stress = state["applied_stress"]
        if not "nodevels" in state: raise KeyError('No nodal velocities found for time-integration')
        v = state["nodevels"]
        if not "nodeveltags" in state: raise KeyError('No nodal tags found for time-integration')
        nodetags = state["nodeveltags"]
        if v.size == 0: v, nodetags = np.empty((0,3)), np.empty((0,2))
        # update state dictionary if force/mobility are python-based
        # so that ExaDiS can internally call the wrappers with up-to-date state
        if self.force_python is not None:
            self.force_python.state = state
        if self.mobility_python is not None:
            self.mobility_python.state = state
        self.dt = pyexadis.integrate(G.net, integrator=self.integrator, nodevels=v, nodetags=nodetags, applied_stress=applied_stress)
            

class Collision:
    """Collision: wrapper class for handling collisions
    """
    def __init__(self, state: dict, collision_mode: str='Retroactive', **kwargs) -> None:
        self.collision_mode = collision_mode
        params = get_exadis_params(state)
        if params.rann < 0.0:
            params.rann = 2.0*params.rtol
        self.collision = pyexadis.make_collision(collision_mode, params=params)
        
    def HandleCol(self, N: DisNetManager, state: dict) -> None:
        G = N.get_disnet(ExaDisNet)
        oldnodes_dict = state.get('oldnodes_dict', None)
        dt = state.get('dt', 0.0)
        if oldnodes_dict != None:
            xold = oldnodes_dict["positions"]
            pyexadis.handle_collision(G.net, collision=self.collision, xold=xold, dt=dt)
        else:
            pyexadis.handle_collision(G.net, collision=self.collision)
        return state


class Topology:
    """Topology: wrapper class for handling topology (e.g. split multi nodes)
    """
    def __init__(self, state: dict, topology_mode: str='TopologyParallel', **kwargs) -> None:
        self.topology_mode = topology_mode
        params = get_exadis_params(state)
        splitMultiNodeAlpha = kwargs.get('splitMultiNodeAlpha', 1e-3)
        
        force_module = get_module_arg('Topology::'+self.topology_mode, kwargs, 'force')
        force, self.force_python = get_exadis_force(force_module, state, params)
        if self.topology_mode == 'TopologyParallel' and self.force_python is not None:
            raise TypeError('TopologyParallel requires pyexadis force module')
        
        mobility_module = get_module_arg('Topology::'+self.topology_mode, kwargs, 'mobility')
        mobility, self.mobility_python = get_exadis_mobility(mobility_module, state, params)
        if self.topology_mode == 'TopologyParallel' and self.mobility_python is not None:
            raise TypeError('TopologyParallel requires pyexadis mobility module')
        
        topolparams = pyexadis.Topology_Params(splitMultiNodeAlpha)
        self.topology = pyexadis.make_topology(topology_mode, params=params, topolparams=topolparams,
                                               force=force, mobility=mobility)
        
    def Handle(self, N: DisNetManager, state: dict) -> None:
        dt = state.get('dt', 0.0)
        G = N.get_disnet(ExaDisNet)
        # update state dictionary if force/mobility are python-based
        # so that ExaDiS can internally call the wrappers with up-to-date state
        if self.force_python is not None:
            self.force_python.state = state
        if self.mobility_python is not None:
            self.mobility_python.state = state
        pyexadis.handle_topology(G.net, topology=self.topology, dt=dt)
        return state


class Remesh:
    """Remesh: wrapper class for remeshing operations
    """
    def __init__(self, state: dict, remesh_rule: str='LengthBased', **kwargs) -> None:
        self.remesh_rule = remesh_rule
        params = get_exadis_params(state)
        remove_small_loops = kwargs.get('remove_small_loops', 0)
        coarsen_mode = kwargs.get('coarsen_mode', 1)
        remeshparams = pyexadis.Remesh_Params(remove_small_loops, coarsen_mode)
        self.remesh = pyexadis.make_remesh(remesh_rule, params=params, remeshparams=remeshparams)
        
    def Remesh(self, N: DisNetManager, state: dict) -> None:
        G = N.get_disnet(ExaDisNet)
        pyexadis.remesh(G.net, remesh=self.remesh)
        return state


class CrossSlip:
    """CrossSlip: wrapper class for cross-slip operations
    """
    def __init__(self, state: dict, cross_slip_mode: str='ForceBasedParallel', **kwargs) -> None:
        self.cross_slip_mode = cross_slip_mode
        params = get_exadis_params(state)
        
        force_module = get_module_arg('CrossSlip::'+self.cross_slip_mode, kwargs, 'force')
        force, self.force_python = get_exadis_force(force_module, state, params)
        
        self.cross_slip = pyexadis.make_cross_slip(cross_slip_mode, params=params, force=force)
        
    def Handle(self, N: DisNetManager, state: dict) -> None:
        G = N.get_disnet(ExaDisNet)
        # update state dictionary if force/mobility are python-based
        # so that ExaDiS can internally call the wrappers with up-to-date state
        if self.force_python is not None:
            self.force_python.state = state
        pyexadis.handle_cross_slip(G.net, cross_slip=self.cross_slip)
        return state
        

class SimulateNetwork:
    """SimulateNetwork: simulation driver
    """
    def __init__(self, state: dict, calforce=None, mobility=None, timeint=None, 
                 collision=None, topology=None, remesh=None, cross_slip=None, vis=None,
                 burgmag: float=1.0,
                 loading_mode: str='stress',
                 applied_stress: np.ndarray=np.zeros(6),
                 srate: np.ndarray=np.zeros(6),
                 erate: float=0.0,
                 edir: np.ndarray=np.array([0.,0.,1.]),
                 max_step: int=10,
                 print_freq: int=None,
                 plot_freq: int=None,
                 plot_pause_seconds: float=None,
                 write_freq: int=None,
                 write_dir: str='',
                 exadis_plastic_strain: bool=True,
                 **kwargs) -> None:
        self.calforce = calforce
        self.mobility = mobility
        self.timeint = timeint
        self.collision = collision
        self.topology = topology
        self.remesh = remesh
        self.cross_slip = cross_slip
        self.vis = vis
        self.burgmag = burgmag
        self.loading_mode = loading_mode
        self.srate = srate
        self.erate = erate
        self.rotation = kwargs.get('rotation', None)
        self.max_step = max_step
        self.print_freq = print_freq
        self.plot_freq = plot_freq
        self.plot_pause_seconds = plot_pause_seconds
        self.write_freq = write_freq
        self.write_dir = write_dir
        if self.write_dir and not os.path.exists(self.write_dir):
            os.makedirs(self.write_dir)
        self.restart = kwargs.get("restart", None)
        
        self.num_steps = kwargs.get('num_steps', None)
        self.max_strain = kwargs.get('max_strain', None)
        
        self.exadis_plastic_strain = exadis_plastic_strain
        state["Etot"] = np.zeros(6)
        state["strain"] = 0.0
        state["stress"] = 0.0
        state["density"] = 0.0
        self.results = []
        
        state["applied_stress"] = np.array(applied_stress)
        state["edir"] = np.array(edir) / np.linalg.norm(np.array(edir))
    
    def write_results(self):
        """write_results: write simulation results into a file
        """
        if len(self.results) > 0:
            with open('%s/stress_strain_dens.dat'%self.write_dir, 'w') as f:
                f.write('# Step Strain Stress Density Walltime\n')
                np.savetxt(f, np.array(self.results), fmt='%d %e %e %e %e')
    
    def save_old_nodes(self, N: DisNetManager, state: dict):
        """save_old_nodes: save current nodal positions
        """
        # TO DO: get_nodes_data() function from DisNetManager
        state["oldnodes_dict"] = N.get_disnet(ExaDisNet).get_nodes_data()
        return state
    
    def plastic_strain(self, N: DisNetManager, state: dict):
        """plastic_strain: compute plastic strain
        """
        if self.exadis_plastic_strain:
            # if exadis is calculating plastic strain (much faster)
            # the values will be fetched in update_mechanics() to
            # account for topological operations nodal motion as well
            dEp, dWp = np.zeros(6), np.zeros(3)
        else:
            data = N.export_data()
            nodes = data.get("nodes")
            segs = data.get("segs")
            cell = N.cell
            
            oldnodes_dict = state["oldnodes_dict"]
            rold = oldnodes_dict["positions"]
            
            r = nodes.get("positions")
            segsnid = segs.get("nodeids")
            burgs = segs.get("burgers")
            vol = cell.volume()
            
            r1 = r[segsnid[:,0]]
            r2 = np.array(cell.closest_image(Rref=r1, R=r[segsnid[:,1]]))
            r3 = np.array(cell.closest_image(Rref=r1, R=rold[segsnid[:,0]]))
            r4 = np.array(cell.closest_image(Rref=r3, R=rold[segsnid[:,1]]))
            n = 0.5*np.cross(r2-r3, r1-r4)
            P = np.multiply(n[:,[0,0,0,1,1,1,2,2,2]], burgs[:,[0,1,2,0,1,2,0,1,2]]) # xx,yy,zz,yz,xz,xy
            dEp = 0.5/vol*np.sum(P[:,[0,4,8,5,2,1]] + P[:,[0,4,8,7,6,3]], axis=0) # yz,xz,xy
            dWp = 0.5/vol*np.sum(P[:,[5,2,1]] - P[:,[7,6,3]], axis=0)
            state["density"] = np.linalg.norm(r2-r1, axis=1).sum()/vol/self.burgmag**2
            
        state["dEp"] = dEp
        state["dWp"] = dWp
        
        return state
    
    def step_begin(self, N: DisNetManager, state: dict):
        """step_begin: invoked at the begining of each time step
        """
        pass
        
    def step_integrate(self, N: DisNetManager, state: dict):
        """step_integrate: invoked for time-integration at each time step
        """
        self.save_old_nodes(N, state)
        self.calforce.NodeForce(N, state)
        self.mobility.Mobility(N, state)
        self.timeint.Update(N, state)
        self.plastic_strain(N, state)
        
    def step_post_integrate(self, N: DisNetManager, state: dict):
        """step_post_integrate: invoked after time-integration of each time step
        """
        pass
        
    def step_topological_operations(self, N: DisNetManager, state: dict):
        """step_topological_operations: invoked for handling topological events at each time step
        """
        if self.cross_slip is not None:
            self.cross_slip.Handle(N, state)

        if self.collision is not None:
            self.collision.HandleCol(N, state)
            
        if self.topology is not None:
            self.topology.Handle(N, state)

        if self.remesh is not None:
            self.remesh.Remesh(N, state)
    
    def step_update_response(self, N: DisNetManager, state: dict):
        """step_update_response: update applied stress and rotation if needed
        """
        if self.exadis_plastic_strain:
            # get values of plastic strain computed internally in exadis
            dEp, dWp, state["density"] = N.get_disnet(ExaDisNet).net.get_plastic_strain()
            dEp = np.array(dEp).ravel()[[0,4,8,5,2,1]] # xx,yy,zz,yz,xz,xy
            dWp = np.array(dWp).ravel()[[5,2,1]] # yz,xz,xy
            state["dEp"] = dEp
            state["dWp"] = dWp
        else:
            dEp, dWp = state["dEp"], state["dWp"]
        
        if self.rotation:
            from scipy.spatial.transform import Rotation
            R = Rotation.from_euler('xyz', np.array([1.,-1.,1.])*dWp).as_matrix()
            edir = np.matmul(R, state["edir"])
            state["edir"] = edir / np.linalg.norm(edir)
        
        if self.loading_mode == 'strain_rate':
            A0 = np.outer(state["edir"], state["edir"])
            A = np.hstack([np.diag(A0), A0.ravel()[[5,2,1]]])
            A2 = np.hstack([np.diag(A0), 2.0*A0.ravel()[[5,2,1]]])
            dpstrain = np.dot(dEp, A2)
            dstrain = self.erate * state["dt"]
            Eyoung = 2.0 * state["mu"] * (1.0 + state["nu"])
            dstress = Eyoung * (dstrain - dpstrain)
            state["applied_stress"] += dstress * A
            state["Etot"] += dstrain * A
            state["strain"] = np.dot(state["Etot"], A2)
            state["stress"] = np.dot(state["applied_stress"], A2)
            
        elif self.loading_mode in ['stress', 'stress_rate']:
            if self.loading_mode == 'stress_rate':
                state["applied_stress"] += self.srate * state["dt"]
            state["strain"] = 0.0
            S = np.array(state["applied_stress"][[0,5,4,5,1,3,4,3,2]]).reshape(3,3)
            Sdev = S - np.trace(S)/3.0*np.eye(3)
            state["stress"] = np.sqrt(3.0/2.0*np.dot(Sdev.ravel(), Sdev.ravel())) # von Mises
            
        return state
        
    def step_print_info(self, N: DisNetManager, state: dict):
        """step_print_info: invoked to print info at the end of each step
        """
        if self.print_freq != None:
            if state["istep"] % self.print_freq == 0:
                dt = self.timeint.dt if self.timeint else 0.0
                Nnodes = N.num_nodes()
                elapsed = time.perf_counter()-self.t0
                if self.loading_mode == 'strain_rate':
                    print("step = %d, nodes = %d, dt = %e, strain = %e, elapsed = %.1f sec"%(state["istep"], Nnodes, dt, state["strain"], elapsed))
                else:
                    print("step = %d, nodes = %d, dt = %e, time = %e, elapsed = %.1f sec"%(state["istep"], Nnodes, dt, state["time"], elapsed))
                self.results.append([state["istep"], state["strain"], state["stress"], state["density"], elapsed])
        
    def step_visualize(self, N: DisNetManager, state: dict):
        """step_visualize: invoked to visualize the configuration at the end of each step
        """
        if self.vis != None and self.plot_freq != None:
            if state["istep"] % self.plot_freq == 0:
                self.vis.plot_disnet(N, state=state, trim=True, block=False, pause_seconds=self.plot_pause_seconds)
        
    def step_write_files(self, N: DisNetManager, state: dict):
        """step_write_files: invoked to write files at the end of each step
        """
        if self.write_freq != None:
            if state["istep"] % self.write_freq == 0:
                N.get_disnet(ExaDisNet).write_data(os.path.join(self.write_dir, 'config.%d.data'%state["istep"]))
                # dump current results into file
                if self.print_freq != None: self.write_results()
    
    def step_end(self, N: DisNetManager, state: dict):
        """step_end: invoked at the end of each time step
        """
        pass
    
    def step(self, N: DisNetManager, state: dict):
        """step: take a time step of DD simulation on DisNetManager N
        """
        # Step begin
        self.step_begin(N, state)
        
        # Step time-integrate
        self.step_integrate(N, state)
        
        # Step post-integrate
        self.step_post_integrate(N, state)
        
        # Step topological operations
        self.step_topological_operations(N, state)
        
        # Step update response
        self.step_update_response(N, state)
        
        # Step output and visualization
        self.step_write_files(N, state)
        self.step_print_info(N, state)
        self.step_visualize(N, state)
        
        # Step end
        self.step_end(N, state)
    
    def iterate(self, N: DisNetManager, state: dict):
        """iterate: decide whether to take a next time step or stop the simulation
        """
        if self.max_strain is not None:
            iterate = np.abs(state["strain"]) < self.max_strain
        else:
            iterate = self.tstep < self.stop_step
        if iterate: self.tstep += 1
        return iterate
    
    def run(self, N: DisNetManager, state: dict):
        
        if self.restart is not None:
            raise TypeError('Restart option only supported with SimulateNetworkPerf driver')
            
        if not isinstance(self.timeint, TimeIntegration):
            self.exadis_plastic_strain = False
        
        self.t0 = time.perf_counter()
        
        if self.vis != None and self.plot_freq != None:
            self.vis.plot_disnet(N, state=state, trim=True, block=False)
            
        if self.write_freq != None:
            N.get_disnet(ExaDisNet).write_data(os.path.join(self.write_dir, 'config.0.data'))
        
        # time stepping
        self.tstep = state["istep"] if "istep" in state else 0
        self.stop_step = self.tstep + self.num_steps if self.num_steps is not None else self.max_step
        
        while self.iterate(N, state):
            state["istep"] = self.tstep
            self.step(N, state)
            
        # write results
        if self.print_freq != None:
            self.write_results()

        # plot final configuration
        if self.vis != None:
            self.vis.plot_disnet(N, trim=True, block=False)
            
        t1 = time.perf_counter()
        print('RUN TIME: %f sec' % (t1-self.t0))
        
        return state


class SimulateNetworkPerf(SimulateNetwork):
    """SimulateNetworkPerf: exadis simulation driver optimized for performance
    Uses the driver implemented in driver.cpp
    """
    def __init__(self, *args, **kwargs) -> None:
        super(SimulateNetworkPerf, self).__init__(*args, **kwargs)
        
        self.max_time = kwargs.get('max_time', None)
        self.max_walltime = kwargs.get('max_walltime', None)
        self.out_props = kwargs.get('out_props', None)
        
        self.write_freq_dt = kwargs.get('write_freq_dt', None)
        self.oprecwritefreq = kwargs.get('oprecwritefreq', 0)
        self.oprecfilefreq = kwargs.get('oprecfilefreq', 0)
        self.oprecposfreq = kwargs.get('oprecposfreq', 0)
        
        self.driver = pyexadis.Driver()
    
    def get_exadis_ctrl(self, state: dict):
        """get_exadis_ctrl: instantiate an exadis simulation control object
        """
        ctrl = pyexadis.Driver.Control()
        loading = {
            "strain_rate": pyexadis.Driver.STRAIN_RATE_CONTROL,
            "stress": pyexadis.Driver.STRESS_CONTROL
        }
        if not self.loading_mode in loading:
            raise ValueError(f'Invalid loading mode {self.loading_mode} in SimulateNetworkPerf driver')
        ctrl.loading = loading[self.loading_mode]
        if self.loading_mode == 'strain_rate':
            ctrl.erate = self.erate
            ctrl.edir = np.array(state["edir"])
        ctrl.appstress = np.array(state["applied_stress"][[0,5,4,5,1,3,4,3,2]]).reshape(3,3)
        if self.rotation is not None: ctrl.rotation = self.rotation
        ctrl.printfreq = self.print_freq
        ctrl.propfreq = self.print_freq
        if self.write_freq_dt is not None:
            ctrl.outfreqdt = self.write_freq_dt
        else:
            ctrl.outfreq = self.write_freq
        if self.out_props is not None:
            ctrl.set_props(self.out_props)
        ctrl.oprecwritefreq = self.oprecwritefreq
        ctrl.oprecfilefreq = self.oprecfilefreq
        ctrl.oprecposfreq = self.oprecposfreq
        return ctrl
    
    def run(self, N: DisNetManager, state: dict):
        """run: run DDD simulation
        """
        t0 = time.perf_counter()
        
        # check modules are from exadis
        if self.collision is None:
            self.collision = Collision(collision_mode='None', state=state)
        if self.topology is None:
            self.topology = Topology(topology_mode='None', state=state, force=self.calforce, mobility=self.mobility)
        if self.remesh is None:
            self.remesh = Remesh(remesh_rule='None', state=state)
        
        if any([
            not isinstance(self.calforce, CalForce),
            not isinstance(self.mobility, MobilityLaw),
            not isinstance(self.timeint, TimeIntegration),
            not isinstance(self.collision, Collision),
            not isinstance(self.topology, Topology),
            not isinstance(self.remesh, Remesh),
            (self.cross_slip != None and not isinstance(self.cross_slip, CrossSlip))
        ]):
            raise TypeError("SimulateNetworkPerf can only accept exadis modules.\n"
                            "Adjust modules or use SimulateNetwork driver.")
        if self.timeint.integrator_type == 'EulerForward':
            raise TypeError("SimulateNetworkPerf cannot be used with EulerForward integrator.")
        
        # convert DisNet to a complete exadis system object
        params = get_exadis_params(state)
        system = pyexadis.System(N.get_disnet(ExaDisNet).net, params)
        system.set_neighbor_cutoff(self.calforce.force.neighbor_cutoff)
        
        # set driver
        driver = self.driver
        driver.set_system(system)
        modules = [
            self.calforce.force,
            self.mobility.mobility,
            self.timeint.integrator,
            self.collision.collision,
            self.topology.topology,
            self.remesh.remesh
        ]
        if self.cross_slip != None:
            modules += [self.cross_slip.cross_slip]
        driver.set_modules(*modules)
        
        driver.outputdir = self.write_dir
        driver.set_simulation("" if self.restart is None else self.restart)
        
        # set simulation control
        if self.max_walltime is not None:
            stepper = pyexadis.Driver.MAX_WALLTIME(self.max_walltime)
        elif self.max_time is not None:
            stepper = pyexadis.Driver.MAX_TIME(self.max_time)
        elif self.max_strain is not None:
            stepper = pyexadis.Driver.MAX_STRAIN(self.max_strain)
        elif self.num_steps is not None:
            stepper = pyexadis.Driver.NUM_STEPS(self.num_steps)
        else:
            stepper = pyexadis.Driver.MAX_STEPS(self.max_step)
        ctrl = self.get_exadis_ctrl(state)
        
        # initialize simulation
        driver.initialize(ctrl)
        
        # time stepping
        while stepper.iterate(driver):
            driver.step(ctrl)
        
        # update state dictionary
        state = driver.update_state(state)
        
        timetot = time.perf_counter()-t0
        system.print_timers(timetot=timetot)
        print('RUN TIME: %f sec' % timetot)
        
        return state
        
    def replay(self, N: DisNetManager, state: dict, oprec_files: str):
        """replay: replay DDD simulation from OpRec files
        """
        # convert DisNet to a complete exadis system object
        params = get_exadis_params(state)
        system = pyexadis.System(N.get_disnet(ExaDisNet).net, params)
        system.set_neighbor_cutoff(self.calforce.force.neighbor_cutoff)
        
        # set driver
        driver = pyexadis.Driver(system)
        driver.outputdir = self.write_dir
        driver.set_simulation("" if self.restart is None else self.restart)
        
        # get simulation control
        ctrl = self.get_exadis_ctrl(state)
        
        # replay simulation
        driver.oprec_replay(ctrl, oprec_files)
        
        # update state dictionary
        state = driver.update_state(state)
        
        return state


def read_restart(state: dict, restart_file: str, update_state=True):
    """read_restart: helper function to read exadis restart files
    """
    G = ExaDisNet(pyexadis.Cell(), [], [])
    system = pyexadis.System(G.net, get_exadis_params(state))
    driver = pyexadis.Driver(system)
    if update_state:
        state = driver.read_restart(state, restart_file)
    else:
        driver.read_restart({}, restart_file)
    N = DisNetManager(G)
    return N, restart_file



try:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
except ImportError:
    print('-----------------------------------------')
    print(' cannot import matplotlib or mpl_toolkits')
    print('-----------------------------------------')

class VisualizeNetwork:
    """VisualizeNetwork: class for plotting dislocation network
    """    
    def __init__(self, bounds=None, fig=None, ax=None, **kwargs) -> None:
        self.bounds = bounds
        self.fig, self.ax = fig, ax
        if self.fig == None:
            try: self.fig = plt.figure(figsize=(8,8))
            except NameError: print('plt not defined'); return
        if self.ax == None:
            try: self.ax = plt.axes(projection='3d')
            except NameError: print('plt not defined'); return
        view_init = kwargs.get("view_init")
        if view_init:
            self.ax.view_init(**view_init)
        
    def plot_disnet(self, N: DisNetManager, state: dict={},
                    plot_nodes=True, plot_segs=True, plot_cell=True, trim=False,
                    fig=None, ax=None, block=False, pause_seconds=0.01):
        if fig == None: fig = self.fig
        if ax == None: ax = self.ax
            
        data = N.export_data()
        
        # cell
        cell = data.get("cell")
        cell_origin = np.array(cell.get("origin", np.zeros(3)))
        cell = pyexadis.Cell(h=cell.get("h"), origin=cell_origin, is_periodic=cell.get("is_periodic"))
        h = np.array(cell.h)
        cell_center = cell_origin + 0.5*np.sum(h, axis=0)
        
        # nodes
        nodes = data.get("nodes")
        rn = nodes.get("positions")
        if rn.size > 0:
            rn = np.array(cell.closest_image(Rref=cell_center, R=rn))
            
            # segments
            segs = data.get("segs")
            if segs.get("nodeids").size == 0: plot_segs = False
            p_segs = np.empty((0,6))
            if plot_segs:
                segsnid = segs.get("nodeids")
                r1 = rn[segsnid[:,0]]
                r2 = np.array(cell.closest_image(Rref=cell_center, R=rn[segsnid[:,1]]))
                # handle pbc properly for segments that cross the cell boundary
                hinv = np.linalg.inv(h)
                d = np.max(np.abs(np.dot(r2-r1, hinv.T)), axis=1)
                p_segs = np.hstack((r1[d<0.5], r2[d<0.5]))
        else:
            plot_nodes, plot_segs = False, False

        plt.cla()
        
        # plot segments
        if plot_segs:
            ls = p_segs.reshape((-1,2,3))
            lc = Line3DCollection(ls, linewidths=0.5, colors='b')
            ax.add_collection(lc)

        # plot nodes
        if plot_nodes:
            ax.scatter(rn[:,0], rn[:,1], rn[:,2], c='r', s=4)
        
        # plot cell
        c = cell_origin + np.array([np.zeros(3), h[0], h[0]+h[1], h[1], h[2],
                                    h[0]+h[2], h[0]+h[1]+h[2], h[1]+h[2]])
        if plot_cell:
            boxedges = np.array([[0,1],[1,2],[2,3],[3,0],
                                 [4,5],[5,6],[6,7],[7,4],
                                 [0,4],[1,5],[2,6],[3,7]])
            bc = Line3DCollection(c[boxedges], linewidths=0.5, colors='k', alpha=0.5)
            ax.add_collection(bc)
        
        if not self.bounds is None:
            ax.set_xlim(self.bounds[0][0], self.bounds[1][0])
            ax.set_ylim(self.bounds[0][1], self.bounds[1][1])
            ax.set_zlim(self.bounds[0][2], self.bounds[1][2])
        else:
            # cell bounding box
            ax.set_xlim(np.min(c[:,0]), np.max(c[:,0]))
            ax.set_ylim(np.min(c[:,1]), np.max(c[:,1]))
            ax.set_zlim(np.min(c[:,2]), np.max(c[:,2]))
            
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_zlabel('z')
        try: ax.set_box_aspect(np.diag(h)/np.diag(h).max())
        except AttributeError:
            #print('ax.set_box_aspect does not work')
            pass
        plt.draw()
        plt.show(block=block)
        if pause_seconds > 0: plt.pause(pause_seconds)

        return fig, ax
