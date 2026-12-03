import common.util.stage.*;
import common.util.unit.*;
import common.util.lang.MultiLangCont;
public class ShowStage {
    public static void main(String[] a) throws Exception {
        Boot.init();
        StageMap sm = MapColc.get(a[0]).maps.get(Integer.parseInt(a[1]));
        for (Stage s : sm.list) {
            if (!s.id.toString().endsWith("/" + a[2])) continue;
            System.out.println(s.id + " name=" + MultiLangCont.get(s) + " len=" + s.len + " basehp=" + s.health + " maxEnemies=" + s.max);
            for (SCDef.Line l : s.data.datas) {
                AbEnemy e = l.enemy.get();
                System.out.println("  " + (e == null ? l.enemy : MultiLangCont.get(e) + " #" + l.enemy.id) + " n=" + l.number + " boss=" + l.boss + " mult=" + l.multiple + "% atk%=" + l.mult_atk
                    + " first=" + l.spawn_0 + "-" + l.spawn_1 + "f respawn=" + l.respawn_0 + "-" + l.respawn_1 + "f castle<=" + l.castle_0 + "%");
            }
        }
    }
}
