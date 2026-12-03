import common.battle.SBCtrl;
import common.system.fake.FakeGraphics;
import page.battle.BattleBox;
import utilpc.awt.FG2D;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.File;

/** Draws the battle with BCU's own battle painter (the same one the BCU window uses) into PNG frames. */
public class Render implements BattleBox, BattleBox.OuterBox {
    final int w, h, every;
    final File dir;
    final BBPainter bbp;
    int n = 0, tick = 0;
    String caption = "";   // drawn top-left: what the agent just did

    Render(SBCtrl ctrl, String dir, int w, int h, int every) {
        this.w = w; this.h = h; this.every = every;
        this.dir = new File(dir); this.dir.mkdirs();
        common.CommonStatic.getConfig().ref = false;   // no debug hitboxes
        bbp = new BBPainter(this, ctrl, this);
    }

    /** call once per game frame; saves every `every`-th frame */
    void frame() {
        if (tick++ % every != 0) return;
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = img.createGraphics();
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        FakeGraphics g = new FG2D(g2);
        // camera: zoomed out, scrolled to follow the front line
        bbp.bf.sb.siz = 0f;
        bbp.draw(g);
        if (!caption.isEmpty()) {
            g2.setFont(new Font(Font.SANS_SERIF, Font.BOLD, h / 28));
            g2.setColor(new Color(0, 0, 0, 160));
            g2.fillRect(0, 0, g2.getFontMetrics().stringWidth(caption) + 24, h / 28 + 18);
            g2.setColor(Color.WHITE);
            g2.drawString(caption, 12, h / 28 + 6);
        }
        g2.dispose();
        try { ImageIO.write(img, "png", new File(dir, String.format("f%06d.png", n++))); }
        catch (Exception e) { throw new RuntimeException(e); }
    }

    @Override public int getHeight() { return h; }
    @Override public int getWidth() { return w; }
    @Override public BBPainter getPainter() { return bbp; }
    @Override public void paint() {}
    @Override public void reset() {}
    @Override public void releaseData() {}
    @Override public int getSpeed() { return 0; }
    @Override public void callBack(Object o) {}
}
