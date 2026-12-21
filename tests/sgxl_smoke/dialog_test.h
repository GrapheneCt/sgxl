#ifndef SGXL_SMOKE_DIALOG_TEST_H
#define SGXL_SMOKE_DIALOG_TEST_H

namespace sgt
{
	class Logger;
}

// Runs the native sgxl message dialog API / rendering test (triggered by
// ux0:data/sgxl_dialog_test.txt). Logs DIALOG_TEST PASS/FAIL lines and writes raw display
// dumps ux0:data/dialog_test_<name>.raw for visual inspection.
void runDialogTest(sgt::Logger &log);

#endif /* SGXL_SMOKE_DIALOG_TEST_H */
