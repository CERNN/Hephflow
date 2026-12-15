#define SCALAR_GHOST_INTERFACE ghostInterfaceAxz
#define SCALAR_GHOST_INTERFACE_COPY ghostInterfaceAxzCopy
#include "../scalarTransport/scalar_popLoad.inc"
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
