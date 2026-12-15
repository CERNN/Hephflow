#define SCALAR_GHOST_INTERFACE ghostInterfaceAxx
#define SCALAR_GHOST_INTERFACE_COPY ghostInterfaceAxxCopy
#include "../scalarTransport/scalar_popLoad.inc"
#undef SCALAR_GHOST_INTERFACE
#undef SCALAR_GHOST_INTERFACE_COPY
