import common.CommonStatic;
import common.io.assets.AssetLoader;
import common.pack.UserProfile;

public class Boot {
    static boolean done;
    public static void init() {
        if (done) return;
        System.setProperty("java.awt.headless", "true");
        UserProfile.profile();
        CommonStatic.ctx = new HeadlessContext();
        CommonStatic.def = new NoSound();
        common.system.fake.ImageBuilder.builder = utilpc.awt.FIBI.builder;
        java.io.File af = CommonStatic.ctx.getAssetFile("./assets/");
        java.io.File[] fl = af.listFiles();
        boolean merged = false;
        if (fl != null) for (java.io.File f : fl) if (f.getName().endsWith(".assets.bcuzips")) merged = true;
        if (!merged) {
            System.err.println("Merging BCU asset files (first run only)...");
            try { AssetLoader.merge(); } catch (Exception e) { throw new RuntimeException(e); }
        }
        AssetLoader.load(s -> {});
        UserProfile.getBCData().load(s -> {}, s -> {});
        done = true;
    }
}
