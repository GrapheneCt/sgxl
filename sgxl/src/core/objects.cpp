#include "core/objects.h"

// Resource table / GL object model implementation notes live in objects.h. The tables
// are header-only templates (no allocation, no constructors); this translation unit
// provides an explicit template instantiation of the table.

namespace sgxl {

// Keep at least one explicit instantiation so template errors in the table
// implementation surface at build time.
template class ResourceTable<QueryObject, 2>;

} // namespace sgxl
