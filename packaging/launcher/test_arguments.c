/* The launcher's arguments(), taken from its source, on command lines as Explorer, cmd and PowerShell write them.
 * Runs on Linux: only this function, which calls nothing of Windows but GetCommandLineW.
 *
 *   awk '/^static const wchar_t \*arguments/,/^}/' local-transcribe.c > arguments.inc
 *   gcc -Wall -Wextra -fsanitize=address,undefined -o test_arguments test_arguments.c && ./test_arguments */
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#include <locale.h>
typedef int BOOL; enum { FALSE, TRUE };
static const wchar_t *line;
static const wchar_t *GetCommandLineW(void) { return line; }
#include "arguments.inc"
int main(void)
{
    const wchar_t *cases[][2] = {
        {L"\"C:\\a b\\local-transcribe.exe\" \"C:\\v\\x y.mp4\"", L"\"C:\\v\\x y.mp4\""},
        {L"\"C:\\a b\\local-transcribe.exe\" C:\\v\\a&b%PATH%.mp4", L"C:\\v\\a&b%PATH%.mp4"},
        {L"C:\\tools\\local-transcribe.exe transcribe été.mp4 --model auto", L"transcribe été.mp4 --model auto"},
        {L"local-transcribe  \t devices", L"devices"},
        {L"\"C:\\日本\\local-transcribe.exe\"", L""},
        {L"local-transcribe", L""},
        {L"C:\\\"a b\"\\local-transcribe.exe \"x\\\\\" y", L"\"x\\\\\" y"},
        {L"\"C:\\a\\local-transcribe.exe\" \"\"", L"\"\""},
        {L"", L""},
    };
    int bad = 0;
    setlocale(LC_ALL, "C.UTF-8");
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        line = cases[i][0];
        int ok = wcscmp(arguments(), cases[i][1]) == 0; bad += !ok;
        printf("%s  [%ls] -> [%ls]\n", ok ? "ok " : "BAD", cases[i][0], arguments());
    }
    return bad;
}
