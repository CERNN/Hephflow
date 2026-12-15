#define SCALAR_GHOST_INTERFACE ghostInterfaceAxy
#define SCALAR_GHOST_INTERFACE_COPY ghostInterfaceAxyCopy
#include "../scalarTransport/scalar_popLoad.inc"
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
