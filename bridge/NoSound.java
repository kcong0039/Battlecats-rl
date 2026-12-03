import common.CommonStatic;
import common.pack.Identifier;
import common.util.stage.Music;
import java.io.File;
/** CommonStatic.Itf with sound/saving turned off. */
public class NoSound implements CommonStatic.Itf {
    public void save(boolean save, boolean exit) {}
    public long getMusicLength(Music f) { return 0; }
    public File route(String path) { return new File(path); }
    public void setSE(int mus) {}
    public void setSE(Identifier<Music> mus) {}
    public void setBGM(Identifier<Music> mus) {}
}
