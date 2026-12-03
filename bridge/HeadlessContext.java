import common.CommonStatic;
import common.io.Backup;
import common.io.PackLoader.ZipDesc.FileDesc;
import common.pack.Context;
import org.jetbrains.annotations.NotNull;

import java.io.*;
import java.util.function.Consumer;

/** Minimal BCU Context with no GUI. BCU home folder = system property bcu.home (default "."). */
public class HeadlessContext implements Context {
    final File home = new File(System.getProperty("bcu.home", "."));
    static boolean verbose = Boolean.getBoolean("bcu.verbose");

    public boolean confirmDelete() { return true; }
    public boolean confirmDelete(File f) { return true; }
    public File getAssetFile(String s) { return new File(home, "./assets/" + s); }
    public File getAuxFile(String p) { return new File(home, p); }
    public InputStream getLangFile(String file) {
        File f = new File(home, "./assets/lang/" + CommonStatic.getConfig().lang.code + "/" + file);
        if (f.exists()) try { return new FileInputStream(f); } catch (IOException e) { throw new RuntimeException(e); }
        return ClassLoader.getSystemResourceAsStream("common/util/lang/assets/" + file);
    }
    public File getUserFile(String s) { return new File(home, "./user/" + s); }
    public File getWorkspaceFile(String s) { return new File(home, "./workspace/" + s); }
    public File getBackupFile(String s) { return new File(home, "./backups/" + s); }
    public String getAuthor() { return ""; }
    public void initProfile() {}
    public void noticeErr(Exception e, ErrType t, String str) {
        if (t == ErrType.DEBUG || t == ErrType.INFO) { if (verbose) System.err.println(str); return; }
        System.err.println("[" + t + "] " + str); e.printStackTrace();
    }
    public boolean preload(FileDesc desc) { return false; }
    public void printErr(ErrType t, String str) { if (verbose || t == ErrType.FATAL || t == ErrType.ERROR) System.err.println("[" + t + "] " + str); }
    public void loadProg(String str) { if (verbose) System.err.println(str); }
    public boolean restore(Backup b, Consumer<Double> prog) { return false; }
    @NotNull public File getBCUFolder() { return home; }
}
