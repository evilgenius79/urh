# Use "signed char" for np.int8 samples: the signedness of plain "char" is implementation-defined
# (e.g. unsigned on ARM Linux), which breaks int8 IQ data there (https://github.com/jopohl/urh/issues/1160)
ctypedef fused iq:
    signed char
    unsigned char
    short
    unsigned short
    float

ctypedef iq[:, ::1] IQ

from libc.stdint cimport uint64_t, uint8_t, int64_t

cpdef uint64_t bit_array_to_number(uint8_t[:] bits, int64_t end, int64_t start=*) nogil