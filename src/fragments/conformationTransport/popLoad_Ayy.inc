#define SCALAR_GHOST_INTERFACE ghostInterfaceAyy
#define SCALAR_GHOST_INTERFACE_COPY ghostInterfaceAyyCopy
#include "../scalarTransport/scalar_popLoad.inc"
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
