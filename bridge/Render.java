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
    final SBCtrl ctrl;
    int n = 0, tick = 0;
    String caption = "";   // drawn top-left: what the agent just did

    Render(SBCtrl ctrl, String dir, int w, int h, int every) {
        this.w = w; this.h = h; this.every = every; this.ctrl = ctrl;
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

    /**
     * Draw the current battle once with a chosen camera and save it (JPEG if the name ends in .jpg).
     * zoom 0 = zoomed all the way out (the real game's pinch-out limit), 1 = all the way in;
     * scroll 0 = scrolled to the enemy base (left edge), 1 = scrolled to the cat base (right edge).
     * Returns the camera as JSON so Python can map world positions to screen pixels:
     *   screen_x = (world_x * ratio + off) * siz + pos,   ground line at y = midh.
     */
    String shot(String path, float zoom, float scroll) { return shot(path, zoom, scroll, -1); }

    /** Same, drawn over background number `bgIndex` instead of the stage's own (-1 = own). The real game sometimes
     *  shows a stage over another background than BCU does, so the screen reader trains on many backgrounds. */
    String shot(String path, float zoom, float scroll, int bgIndex) {
        common.battle.StageBasis sb = bbp.bf.sb;
        common.util.pack.Background own = sb.bg;
        if (bgIndex >= 0) {
            common.util.pack.Background b = pickBg(bgIndex);
            if (b != null) sb.bg = b;
        }
        try { return shotNow(path, zoom, scroll, sb); } finally { sb.bg = own; }
    }

    static java.util.List<common.util.pack.Background> plainBgs;
    static common.util.pack.Background pickBg(int i) {
        if (plainBgs == null) {
            plainBgs = new java.util.ArrayList<>();
            for (common.util.pack.Background b : common.pack.UserProfile.getBCData().bgs.getList())
                if (b.effect == -1) plainBgs.add(b);
        }
        return plainBgs.isEmpty() ? null : plainBgs.get(i % plainBgs.size());
    }

    String shotNow(String path, float zoom, float scroll, common.battle.StageBasis sb) {
        int maxW = (int) (sb.st.len * 0.32f + 400);
        float minS = reg(0, maxW), maxS = reg(Float.MAX_VALUE, maxW);
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = img.createGraphics();
        g2.setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
        if (!primed) { bbp.draw(new FG2D(g2)); primed = true; }   // first draw resets the camera for this size
        float siz = minS + Math.max(0, Math.min(1, zoom)) * (maxS - minS) * 0.999f;
        sb.siz = siz;
        sb.pos = (int) (Math.max(0, Math.min(1, scroll)) * (w - maxW * siz));
        bbp.draw(new FG2D(g2));
        g2.dispose();
        try { ImageIO.write(img, path.endsWith(".jpg") ? "jpg" : "png", new File(path)); }
        catch (Exception e) { throw new RuntimeException(e); }
        return "{\"siz\":" + sb.siz + ",\"pos\":" + sb.pos + ",\"ratio\":0.32,\"off\":200,\"w\":" + w + ",\"h\":" + h
                + ",\"minSiz\":" + minS + ",\"maxSiz\":" + maxS + "}";
    }
    boolean primed = false;

    /** BBPainter.getReulatedSiz: the zoom limits for this screen size */
    float reg(float size, int maxW) {
        if (size * 510 > h) size = 1f * h / 510;
        if (size * 510 * 3 < h) size = 1f * h / (510 * 3);
        if (size * maxW < w) size = 1f * w / maxW;
        return size;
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
