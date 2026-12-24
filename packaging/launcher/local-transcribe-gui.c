/* local-transcribe-gui.exe: starts the window with the bundle's own Python, and this program's arguments unchanged.
 *
 *   <this folder>\runtime\python\pythonw.exe -I -B -m local_transcribe_gui <arguments>
 *
 * A program without a console, as pythonw.exe is: no black window opens with the window. Videos and folders dropped on
 * it arrive as its arguments, and the window lists them. It waits for the window to end, to say in a box what went
 * wrong when the window could not start: pythonw.exe itself says nothing. Built with mingw-w64 (build.sh). */
#define _WIN32_WINNT 0x0A00
#include <windows.h>
#include <wchar.h>

#define PYTHON L"runtime\\python\\pythonw.exe"
#define OPTIONS L" -I -B -m local_transcribe_gui"
#define LONGEST 32768 /* characters: CreateProcess's limit on a command line, its NUL included */

static void say(const wchar_t *text)
{
    MessageBoxW(NULL, text, L"local-transcribe", MB_OK | MB_ICONERROR);
}

/* What follows the program's name on the command line, as it was written: quoting the arguments again would need every
 * rule of how programs split them */
static const wchar_t *arguments(void)
{
    const wchar_t *p = GetCommandLineW();
    BOOL quoted = FALSE;
    for (; *p && (quoted || (*p != L' ' && *p != L'\t')); p++)
        if (*p == L'"')
            quoted = !quoted;
    while (*p == L' ' || *p == L'\t')
        p++;
    return p;
}

/* No job ties the window to this process, unlike the core to local-transcribe.exe: when the session ends, Windows
 * tells the window, which closes as it should, and tells this process nothing before ending it. */
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE previous, PWSTR line, int show)
{
    static wchar_t folder[LONGEST], command[LONGEST + 64], message[2 * LONGEST];
    STARTUPINFOW start = {0};
    PROCESS_INFORMATION window;
    const wchar_t *rest = arguments();
    DWORD n = GetModuleFileNameW(NULL, folder, LONGEST), code = 1;
    (void)instance, (void)previous, (void)line, (void)show;

    if (n == 0 || n >= LONGEST) {
        say(L"local-transcribe-gui.exe cannot find its own folder.");
        return 1;
    }
    while (n && folder[n - 1] != L'\\')
        n--;
    folder[n] = 0;
    if (n + lstrlenW(PYTHON OPTIONS) + lstrlenW(rest) + 4 > LONGEST) {
        say(L"Too many files were given at once: the command line is too long. Open the window alone, then drop the "
            L"videos or their folder on it.");
        return 1;
    }
    swprintf(command, LONGEST, L"%ls" PYTHON, folder);
    if (GetFileAttributesW(command) == INVALID_FILE_ATTRIBUTES) {
        swprintf(message, 2 * LONGEST, L"%ls was not found: local-transcribe-gui.exe runs only from its whole folder.\n\n"
                 L"If you opened it inside the zip file, extract the zip first (right-click it, Extract All).", command);
        say(message);
        return 1;
    }
    swprintf(command, LONGEST, L"\"%ls" PYTHON L"\"" OPTIONS L"%ls%ls", folder, *rest ? L" " : L"", rest);

    start.cb = sizeof start;
    if (!CreateProcessW(NULL, command, NULL, NULL, FALSE, 0, NULL, NULL, &start, &window)) {
        swprintf(message, 2 * LONGEST, L"Windows error %lu starting %ls", GetLastError(), command);
        say(message);
        return 1;
    }
    WaitForSingleObject(window.hProcess, INFINITE);
    GetExitCodeProcess(window.hProcess, &code);
    if (code == STATUS_DLL_NOT_FOUND || code == STATUS_ENTRYPOINT_NOT_FOUND) { /* Python itself could not start */
        swprintf(message, 2 * LONGEST, L"The window cannot start (0x%08lX): a file of its folder is missing or is not "
                 L"the right one.\n\nExtract the zip again (right-click it, Extract All).", code);
        say(message);
    } else if (code >= 0xC0000000 && code != STATUS_CONTROL_C_EXIT) { /* a crash */
        swprintf(message, 2 * LONGEST, L"The window ended unexpectedly (0x%08lX).\n\nREADME.txt, under REPORTING A "
                 L"PROBLEM, says what to send.", code);
        say(message);
    } else if (code != 0) { /* an error of Python's, written where nobody reads it */
        swprintf(message, 2 * LONGEST, L"The window could not start, or ended on an error (exit code %lu).\n\n"
                 L"README.txt, under REPORTING A PROBLEM, says how to see why.", code);
        say(message);
    }
    return (int)code;
}
