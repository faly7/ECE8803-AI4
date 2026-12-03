import pickle
import re
import zlib
import numpy as np


class LegacyDtype:
    def __init__(self, specification, *unused):
        if not isinstance(specification,str) or not re.fullmatch(r"[<>=|]?[biufcOUS?]\d*",specification):
            raise ValueError("Unsupported numeric array type.")
        self.specification=specification
        self.state=None

    def __setstate__(self,state):
        self.state=state

    def numeric(self):
        dtype=np.dtype(self.specification)
        if self.state and self.state[1] in ("<",">","=","|"):
            dtype=dtype.newbyteorder(self.state[1])
        return dtype


class LegacyArray:
    __slots__=("shape","dtype","fortran","payload","compressed")

    def __setstate__(self,state):
        version,self.shape,self.dtype,self.fortran,data=state
        if version!=1 or not isinstance(self.dtype,LegacyDtype):
            raise ValueError("Unsupported array state.")
        if any(not isinstance(n,int) or n<0 for n in self.shape):
            raise ValueError("Invalid array shape.")
        kind=self.dtype.numeric().kind
        self.compressed=False
        if kind=="O":
            if not isinstance(data,list) or len(data)!=int(np.prod(self.shape)):
                raise ValueError("Invalid object-array payload.")
            self.payload=data
        else:
            if isinstance(data,str):
                data=data.encode("latin1")
            if not isinstance(data,bytes) or len(data)!=int(np.prod(self.shape))*self.dtype.numeric().itemsize:
                raise ValueError("Invalid numeric-array payload.")
            self.compressed=len(data)>256
            self.payload=zlib.compress(data,1) if self.compressed else data

    def values(self):
        if self.dtype.numeric().kind=="O":
            return self.payload
        raw=zlib.decompress(self.payload) if self.compressed else self.payload
        return np.frombuffer(raw,dtype=self.dtype.numeric()).reshape(self.shape,order="F" if self.fortran else "C")


class LegacyRecord:
    def __init__(self,*args,**kwargs):
        self.args=args
        self.kwargs=kwargs

    def __setstate__(self,state):
        self.state=state


def reconstruct_array(array_type,shape,typecode):
    if array_type is not LegacyArray:
        raise ValueError("Unexpected reconstructed array class.")
    return LegacyArray()


def reconstruct_index(index_type,state):
    if index_type is not LegacyRecord or not isinstance(state,dict):
        raise ValueError("Unsupported index.")
    value=LegacyRecord()
    value.state=state
    return value


def reconstruct_scalar(dtype,data):
    if not isinstance(dtype,LegacyDtype) or dtype.numeric().kind=="O":
        raise ValueError("Unsupported scalar.")
    if isinstance(data,str):
        data=data.encode("latin1")
    return np.frombuffer(data,dtype=dtype.numeric(),count=1)[0].item()


# Rebuilds only plain arrays and frame records from the old pickle; any other class is rejected.
class WaferDataUnpickler(pickle.Unpickler):
    permitted={
        ("pandas.core.frame","DataFrame"):LegacyRecord,
        ("pandas.core.internals","BlockManager"):LegacyRecord,
        ("pandas.indexes.base","_new_Index"):reconstruct_index,
        ("pandas.indexes.base","Index"):LegacyRecord,
        ("pandas.indexes.range","RangeIndex"):LegacyRecord,
        ("numpy.core.multiarray","_reconstruct"):reconstruct_array,
        ("numpy","ndarray"):LegacyArray,
        ("numpy","dtype"):LegacyDtype,
        ("numpy.core.multiarray","scalar"):reconstruct_scalar,
        ("__builtin__","slice"):slice,
    }

    def find_class(self,module,name):
        key=(module,name)
        if key not in self.permitted:
            raise pickle.UnpicklingError(f"Unsupported data constructor {module}.{name}")
        return self.permitted[key]


def read_legacy(path):
    with open(path,"rb") as source:
        return WaferDataUnpickler(source,encoding="latin1").load()
