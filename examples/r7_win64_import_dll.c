/* DLL side of examples/r7_win64_import_test.lat: the exported data and accessors that
 * see it from inside the DLL */
__declspec(dllexport) long long r7_dll_counter = 41;
__declspec(dllexport) long long r7_dll_table[4];

__declspec(dllexport) long long r7_dll_get_counter(void) { return r7_dll_counter; }
__declspec(dllexport) void r7_dll_set_counter(long long v) { r7_dll_counter = v; }
__declspec(dllexport) long long r7_dll_get_table(int i) { return r7_dll_table[i]; }
