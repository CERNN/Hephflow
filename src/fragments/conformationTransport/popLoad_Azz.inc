#define SCALAR_GHOST_INTERFACE ghostInterfaceAzz
#define SCALAR_GHOST_INTERFACE_COPY ghostInterfaceAzzCopy
#include "../scalarTransport/scalar_popLoad.inc"
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
