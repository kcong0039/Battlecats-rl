import common.CommonStatic;
import common.battle.*;
import common.battle.data.MaskAtk;
import common.battle.data.MaskEnemy;
import common.battle.data.MaskEntity;
import common.battle.entity.*;
import common.pack.UserProfile;
import common.util.Data;
import common.util.stage.*;
import common.util.unit.*;

import java.io.*;
import java.lang.reflect.Field;
import java.util.*;

/**
 * Headless BCU battle server, v2: generic across stages and lineups.
 *
 * Commands (one per line, replies are one JSON line):
 *   reset <seed> <mapColc> <map> <stageId> <star> <treasures: max | none | 0-1 fraction | p:E:I:C progress> <lineup>
 *       lineup = 10 comma-separated "unitId:form:level" or "-"
 *   step <action> <frames>     action: -1 wait, 0-9 deploy slot, 10 wallet, 11 cannon
 *   stages <mapColc> <map>     list stage ids in a map
 *   quit
 *
 * Every unit/enemy type is described by a static feature vector ("types"), sent the
 * first time that type appears in an episode. Entities then reference it by key.
 */
public class Bridge2 {
    static SBCtrl ctrl;
    static Render snapper;  // one-off frames with a chosen camera ("snap"), for training the real-game screen reader
    static Render render;   // non-null while recording frames ("record <dir> <w> <h> <every>")
    static BasisLU basis;
    static PrintStream out;

    static final CommonStatic.FakeKey NO_KEYS = new CommonStatic.FakeKey() {
        public boolean pressed(int i, int j) { return false; }
        public void remove(int i, int j) {}
    };

    // ---- static feature description of a unit or enemy ----
    static final String[] PROCS = {"KB", "STOP", "SLOW", "CRIT", "WAVE", "MINIWAVE", "VOLC", "MINIVOLC", "WEAK",
            "CURSE", "WARP", "STRONG", "LETHAL", "BREAK", "SHIELDBREAK", "SATK", "BARRIER", "DEMONSHIELD",
            "BURROW", "REVIVE", "METALKILL", "IMUKB", "IMUSTOP", "IMUSLOW", "IMUWAVE", "IMUWEAK", "IMUVOLC",
            "IMUWARP", "IMUCURSE", "DMGCUT", "SUMMON", "TOXIC_POISON"};
    static final int N_TRAITS = 17, N_ABI = 22;
    public static final List<String> FEATURE_NAMES = new ArrayList<>();
    static {
        Collections.addAll(FEATURE_NAMES, "hp", "dps", "range", "speed", "area", "long_distance", "omni",
                "knockbacks", "attack_interval", "value");
        // Same order as BCU's Data.TRAIT_* ids
        String[] tr = {"red", "floating", "black", "metal", "angel", "alien", "zombie", "aku", "relic",
                "traitless", "eva", "witch", "baron", "beast", "sage", "villain", "infh"};
        for (String t : tr) FEATURE_NAMES.add("trait_" + t);
        String[] ab = {"strong_vs", "resist", "massive", "target_only", "metal_body", "wave_block", "sniper_immune",
                "timestop_immune", "ghost", "zombie_killer", "witch_killer", "glass", "theme_immune", "eva_killer",
                "imu_surge_wave", "insane_resist", "insane_damage", "baron_killer", "colossus_killer", "surge_block",
                "sage_killer", "villain_killer"};
        for (String a : ab) FEATURE_NAMES.add("abi_" + a);
        for (String p : PROCS) FEATURE_NAMES.add("proc_" + p.toLowerCase());
    }

    static final IdentityHashMap<Object, Integer> typeKey = new IdentityHashMap<>();
    static final List<String> newTypes = new ArrayList<>();

    static int typeOf(Entity e) {
        Object k = e.data;
        Integer key = typeKey.get(k);
        if (key != null) return key;
        key = typeKey.size();
        typeKey.put(k, key);
        newTypes.add("[" + key + "," + json(features(e)) + "," + typeName(e) + "]");
        return key;
    }

    static String typeName(Entity e) {
        Object p = e.data.getPack();
        String id = p instanceof Form ? "u" + ((Form) p).unit.id.id + "f" + ((Form) p).fid
                : p instanceof AbEnemy ? "e" + ((AbEnemy) p).getID().id : "?";
        return "\"" + id + "\"";
    }

    static double[] features(Entity e) {
        MaskEntity d = e.data;
        double[] f = new double[FEATURE_NAMES.size()];
        double scale = e instanceof EEnemy ? ((EEnemy) e).mula : (d.getHp() > 0 ? (double) e.maxH / d.getHp() : 1);
        int itv = Math.max(d.getItv(), 1);
        int i = 0;
        f[i++] = e.maxH;
        f[i++] = d.allAtk() * scale * 30.0 / itv;
        f[i++] = d.getRange();
        f[i++] = d.getSpeed();
        f[i++] = d.isRange() ? 1 : 0;
        boolean ld = false, omni = false;
        try {
            MaskAtk a = d.getAtkModel(0);
            if (a != null) { omni = a.isOmni(); ld = !omni && (a.getShortPoint() != 0 || a.getLongPoint() != 0); }
        } catch (Exception ignored) {}
        f[i++] = ld ? 1 : 0;
        f[i++] = omni ? 1 : 0;
        f[i++] = d.getHb();
        f[i++] = itv / 30.0;
        f[i++] = e instanceof EEnemy && d instanceof MaskEnemy ? ((MaskEnemy) d).getDrop() / 100.0 : priceOf(e);
        try {
            for (Trait t : d.getTraits()) {
                int id = t.id.id;
                if (t.id.pack.equals(Identifier_DEF()) && id < N_TRAITS) f[10 + id] = 1;
            }
        } catch (Exception ignored) {}
        int abi = d.getAbi();
        for (int b = 0; b < N_ABI; b++) f[10 + N_TRAITS + b] = (abi >> b & 1);
        Object proc = d.getProc();
        for (int p = 0; p < PROCS.length; p++) {
            try {
                Field fl = proc.getClass().getField(PROCS[p]);
                Object it = fl.get(proc);
                boolean ex = (boolean) it.getClass().getMethod("exists").invoke(it);
                f[10 + N_TRAITS + N_ABI + p] = ex ? 1 : 0;
            } catch (Exception ignored) {}
        }
        return f;
    }

    static String DEF_PACK = null;
    static String Identifier_DEF() {
        if (DEF_PACK == null) DEF_PACK = common.pack.Identifier.DEF;
        return DEF_PACK;
    }

    static double priceOf(Entity e) {
        if (e instanceof EUnit) {
            int[] idx = ((EUnit) e).index;
            if (idx != null && ctrl.sb.elu.price[idx[0]][idx[1]] > 0) return ctrl.sb.elu.price[idx[0]][idx[1]] / 100.0;
        }
        return 0;
    }

    static String json(double[] f) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < f.length; i++) {
            if (i > 0) s.append(",");
            double v = f[i];
            if (v == Math.rint(v) && Math.abs(v) < 1e15) s.append((long) v); else s.append(String.format(Locale.ROOT, "%.4g", v));
        }
        return s.append("]").toString();
    }

    public static void main(String[] a) throws Exception {
        out = new PrintStream(new FileOutputStream(FileDescriptor.out), true);
        System.setOut(System.err);
        Boot.init();
        CommonStatic.getConfig().buttonDelay = false;
        CommonStatic.getConfig().twoRow = true;
        CommonStatic.getConfig().performanceModeBattle = false;

        BufferedReader in = new BufferedReader(new InputStreamReader(System.in));
        out.println("{\"ready\":true,\"features\":" + jsonStrings(FEATURE_NAMES) + "}");
        String line;
        while ((line = in.readLine()) != null) {
            String[] t = line.trim().split("\\s+");
            try {
                switch (t[0]) {
                    case "reset": render = null; reset(t); out.println(state(true)); break;
                    case "record": render = new Render(ctrl, t[1], Integer.parseInt(t[2]), Integer.parseInt(t[3]), Integer.parseInt(t[4]));
                        render.frame(); out.println("{\"ok\":1}"); break;
                    case "snap": {   // snap <path> <w> <h> <zoom 0-1> <scroll 0-1>: one frame with a chosen camera
                        int sw = Integer.parseInt(t[2]), shh = Integer.parseInt(t[3]);
                        if (snapper == null || snapper.w != sw || snapper.h != shh || snapper.ctrl != ctrl) snapper = new Render(ctrl, "/tmp", sw, shh, 1);
                        out.println(snapper.shot(t[1], Float.parseFloat(t[4]), Float.parseFloat(t[5]), t.length > 6 ? Integer.parseInt(t[6]) : -1));
                        break;
                    }
                    case "caption": if (render != null) render.caption = line.length() > 8 ? line.substring(8) : ""; out.println("{\"ok\":1}"); break;
                    case "step": {
                        int act = Integer.parseInt(t[1]), frames = Integer.parseInt(t[2]);
                        boolean ok = apply(act);
                        stepDmg = 0; stepKills = 0; stepBounty = 0; stepLostValue = 0; stepLostCheap = 0; stepCatDmg = 0;
                        for (int f = 0; f < frames && result() == 0; f++) { ctrl.update(); track(); if (render != null) render.frame(); }
                        out.println(state(ok));
                        break;
                    }
                    case "stages": {
                        StageMap sm = MapColc.get(t[1]).maps.get(Integer.parseInt(t[2]));
                        List<String> ids = new ArrayList<>();
                        for (Stage s : sm.list) ids.add(s.id.toString());
                        out.println("{\"stages\":" + jsonStrings(ids) + ",\"stars\":" + Arrays.toString(sm.stars) + "}");
                        break;
                    }
                    case "unitmeta": unitMeta(); break;
                    case "catalog": catalog(Integer.parseInt(t[1])); break;
                    case "stageinfo": stageInfo(t[1], Integer.parseInt(t[2]), t[3], t.length > 4 ? Integer.parseInt(t[4]) : 0); break;
                    case "maps": {
                        MapColc mcc = MapColc.get(t[1]);
                        StringBuilder sb2 = new StringBuilder("{\"maps\":[");
                        for (int i = 0; i < mcc.maps.size(); i++) {
                            StageMap smm = mcc.maps.get(i);
                            if (i > 0) sb2.append(",");
                            sb2.append("[").append(smm.list.size()).append(",").append(smm.stars.length).append("]");
                        }
                        out.println(sb2.append("]}"));
                        break;
                    }
                    case "quit": return;
                    default: out.println("{\"error\":\"unknown command\"}");
                }
            } catch (Exception ex) {
                String msg = String.valueOf(ex).replace("\"", "'");
                out.println("{\"error\":\"" + msg + "\"}");
            }
        }
    }

    static String jsonStrings(List<String> l) {
        StringBuilder s = new StringBuilder("[");
        for (int i = 0; i < l.size(); i++) s.append(i > 0 ? "," : "").append("\"").append(l.get(i)).append("\"");
        return s.append("]").toString();
    }

    static void reset(String[] t) {
        long seed = Long.parseLong(t[1]);
        StageMap sm = MapColc.get(t[2]).maps.get(Integer.parseInt(t[3]));
        Stage stage = null;
        for (Stage s : sm.list) if (s.id.toString().endsWith("/" + t[4])) stage = s;
        if (stage == null) throw new IllegalArgumentException("stage not found");
        int star = Integer.parseInt(t[5]);
        BasisLU b = buildLineup(t[7]).copy();
        if (t[6].startsWith("p:")) {
            // Progress-based treasures: "p:E:I:C" = chapters' worth of treasures from Empire of Cats, Into the Future
            // and Cats of the Cosmos (0-3 each, fractions = part of a chapter). Only what a player has earned
            // before this stage. Tech (cat base) upgrades are kept.
            String[] p = t[6].split(":");
            double e = Double.parseDouble(p[1]) / 3, it = Double.parseDouble(p[2]) / 3, c = Double.parseDouble(p[3]);
            Treasure tr = b.t();
            for (int i = 0; i < tr.trea.length; i++) tr.trea[i] = (int) Math.round(tr.trea[i] * e);
            for (int i = 0; i < tr.fruit.length; i++) tr.fruit[i] = (int) Math.round(tr.fruit[i] * it);
            // crystals (alien / starred-alien strength) are counted in whole treasure sets, not scaled by quality:
            // p:E:I:C[:alienCrystals 0-600[:starCrystals 0-1500]]
            tr.alien = p.length > 4 ? (int) Math.round(Double.parseDouble(p[4])) : (int) Math.round(tr.alien * it);
            tr.star = p.length > 5 ? (int) Math.round(Double.parseDouble(p[5])) : (int) Math.round(tr.star * c / 3);
            for (int i = 0; i < tr.gods.length; i++) tr.gods[i] = (int) Math.round(tr.gods[i] * Math.max(0, Math.min(1, c - i)));
        } else {
        double tf = t[6].equals("none") ? 0 : t[6].equals("max") ? 1 : Double.parseDouble(t[6]);
        if (tf < 1) {
            // Scale treasures (story/fruit/god/alien/star) down to a fraction of max. Tech upgrades are kept.
            Treasure tr = b.t();
            for (int i = 0; i < tr.trea.length; i++) tr.trea[i] = (int) Math.round(tr.trea[i] * tf);
            for (int i = 0; i < tr.fruit.length; i++) tr.fruit[i] = (int) Math.round(tr.fruit[i] * tf);
            for (int i = 0; i < tr.gods.length; i++) tr.gods[i] = (int) Math.round(tr.gods[i] * tf);
            tr.alien = (int) Math.round(tr.alien * tf); tr.star = (int) Math.round(tr.star * tf);
        }
        }
        basis = b;
        typeKey.clear();
        stepDmg = 0; stepKills = 0; stepBounty = 0; stepLostValue = 0; stepLostCheap = 0; stepCatDmg = 0;
        slotKeyCache.clear();
        unitPrice.clear();
        lastHp.clear();
        ctrl = new SBCtrl(NO_KEYS, stage, star, b, new int[1], seed);
    }

    static BasisLU buildLineup(String spec) {
        BasisLU b = new BasisLU(BasisSet.def());
        LineUp lu = b.lu;
        String[] parts = spec.split(",");
        for (int k = 0; k < 10 && k < parts.length; k++) {
            if (parts[k].equals("-")) continue;
            String[] p = parts[k].split(":");
            Unit u = UserProfile.getBCData().units.get(Integer.parseInt(p[0]));
            Form f = u.forms[Math.min(Integer.parseInt(p[1]), u.forms.length - 1)];
            lu.fs[k / 5][k % 5] = f;
            lu.setLv(u, makeLevel(f, Integer.parseInt(p[2])));
        }
        lu.renew();
        return b;
    }

    static Level makeLevel(Form f, int lv) {
        Level l = new Level(f.du.getPCoin() == null ? 0 : f.du.getPCoin().info.size());
        int cap = Math.max(1, f.unit.max);
        l.setLevel(Math.min(lv, cap));
        if (lv > cap && f.unit.maxp > 0) l.setPlusLevel(Math.min(lv - cap, f.unit.maxp));
        return l;
    }

    /** One line per unit: id, form, rarity, display key, features at this level, base price, respawn frames. */
    /** How each cat is obtained, from the game's own data: unitbuy.csv (unlock type, source code) and
     *  GatyaDataSetR1.csv (how many gacha banners include it: permanent-pool cats are in hundreds, collabs in few).
     *  Prints [[id, rarity, unlockType(col12), source(col23), unlockStage(col0), bannerCount], ...]. */
    static void unitMeta() {
        Map<Integer, Integer> banners = new HashMap<>();
        for (String line : common.system.files.VFile.readLine("./org/data/GatyaDataSetR1.csv"))
            for (String x : line.split(",")) {
                x = x.trim();
                if (x.isEmpty()) continue;
                try { int id = Integer.parseInt(x); if (id >= 0) banners.merge(id, 1, Integer::sum); } catch (NumberFormatException e) { }
            }
        StringBuilder sb = new StringBuilder("{\"units\":[");
        int i = 0;
        for (String line : common.system.files.VFile.readLine("./org/data/unitbuy.csv")) {
            String[] c = line.split(",");
            if (c.length < 24) { i++; continue; }
            if (sb.charAt(sb.length() - 1) != '[') sb.append(',');
            sb.append('[').append(i).append(',').append(c[13].trim()).append(',').append(c[12].trim()).append(',')
              .append(c[23].trim()).append(',').append(c[0].trim()).append(',').append(banners.getOrDefault(i, 0)).append(']');
            i++;
        }
        out.println(sb.append("]}"));
    }

    static void catalog(int lv) {
        if (ctrl == null) throw new IllegalStateException("reset a battle first");
        StringBuilder s = new StringBuilder("{\"units\":[");
        boolean first = true;
        for (Unit u : UserProfile.getBCData().units.getList()) {
            for (int fi = 0; fi < u.forms.length; fi++) {
                try {
                    Form f = u.forms[fi];
                    EForm ef = new EForm(f, makeLevel(f, lv));
                    EUnit e = ef.getEntity(ctrl.sb, null, false, false);
                    double[] feat = features(e);
                    feat[9] = f.du.getPrice() * 1.5;
                    if (!first) s.append(",");
                    first = false;
                    s.append("[").append(u.id.id).append(",").append(fi).append(",").append(u.rarity).append(",")
                     .append(json(feat)).append(",").append(f.du.getPrice() * 1.5).append(",").append(f.du.getRespawn()).append("]");
                } catch (Throwable ex) { /* skip units that can't be built headless */ }
            }
        }
        out.println(s.append("]}"));
    }

    /** Traits and counts of enemies scripted in a stage. */
    static void stageInfo(String mc, int map, String sid, int star) {
        StageMap sm = MapColc.get(mc).maps.get(map);
        Stage stage = null;
        for (Stage st : sm.list) if (st.id.toString().endsWith("/" + sid)) stage = st;
        if (stage == null) throw new IllegalArgumentException("stage not found");
        int[] traits = new int[N_TRAITS];
        List<String> es = new ArrayList<>();
        for (SCDef.Line l : stage.data.datas) {
            Object ab = l.enemy == null ? null : l.enemy.get();
            if (!(ab instanceof Enemy)) continue;
            Enemy en = (Enemy) ab;
            es.add("\"e" + en.id.id + "\"");
            try { for (Trait tr : en.de.getTraits()) if (tr.id.id < N_TRAITS) traits[tr.id.id]++; } catch (Exception ignored) {}
        }
        // restrictions (CotC etc.): rarity mask, max cats on field, one row only, cost range, allowed/banned cat group,
        // and stage limits (max money, global cooldown/cost, max spawns)
        Limit lim = stage.getLim(star);
        StringBuilder ls = new StringBuilder("{\"rare\":" + lim.rare + ",\"num\":" + lim.num + ",\"line\":" + lim.line
            + ",\"min\":" + lim.min + ",\"max\":" + lim.max + ",\"pmul\":" + (1 + stage.getCont().price * 0.5));
        if (lim.group != null) {
            List<String> gu = new ArrayList<>();
            for (common.util.unit.Unit u : lim.group.set) gu.add(String.valueOf(u.id.id));
            ls.append(",\"gtype\":").append(lim.group.type).append(",\"gunits\":[").append(String.join(",", gu)).append("]");
        }
        if (lim.stageLimit != null) {
            common.util.stage.StageLimit sl = lim.stageLimit;
            ls.append(",\"maxMoney\":").append(sl.maxMoney).append(",\"globalCooldown\":").append(sl.globalCooldown)
              .append(",\"globalCost\":").append(sl.globalCost).append(",\"maxSpawn\":").append(sl.maxUnitSpawn)
              .append(",\"rarityDeploy\":").append(Arrays.toString(sl.rarityDeployLimit));
        }
        ls.append("}");
        out.println("{\"traits\":" + Arrays.toString(traits) + ",\"enemies\":[" + String.join(",", es) + "],\"len\":" + stage.len
            + ",\"basehp\":" + stage.health + ",\"stars\":" + Arrays.toString(sm.stars) + ",\"lim\":" + ls + "}");
    }

    static boolean apply(int act) {
        StageBasis sb = ctrl.sb;
        if (act < 0) return true;
        if (act <= 9) {
            int i = act / 5, j = act % 5;
            if (sb.elu.price[i][j] < 0 || sb.elu.cool[i][j] > 0 || sb.money < sb.elu.price[i][j]) return false;
            ctrl.action.add(act);
            return true;
        }
        if (act == 10) {
            if (sb.work_lv >= 8 || sb.money <= sb.upgradeCost) return false;
            ctrl.action.add(-1);
            return true;
        }
        if (act == 11) {
            if (sb.cannon < sb.maxCannon) return false;
            ctrl.action.add(-2);
            return true;
        }
        return false;
    }

    static int result() {
        if (ctrl.sb.ebase.health <= 0) return 1;
        if (ctrl.sb.ubase.health <= 0) return -1;
        return 0;
    }

    // ---- per-step event tracking for rewards ----
    static final IdentityHashMap<Entity, Long> lastHp = new IdentityHashMap<>();
    static final IdentityHashMap<Entity, Double> unitPrice = new IdentityHashMap<>();
    static long stepDmg, stepCatDmg; static int stepKills; static long stepBounty; static double stepLostValue, stepLostCheap;

    static void track() {
        StageBasis sb = ctrl.sb;
        for (Entity e : sb.le) {
            Long last = lastHp.get(e);
            long hp = Math.max(e.health, 0);
            if (last == null) {
                lastHp.put(e, hp);
                if (e.dire == -1) unitPrice.put(e, priceOf(e));
                continue;
            }
            if (e.dire == 1) {
                if (last > hp) stepDmg += last - hp;
                if (last > 0 && hp <= 0) {
                    stepKills++;
                    if (e.data instanceof MaskEnemy)
                        stepBounty += (long) (((MaskEnemy) e.data).getDrop() * sb.b.t().getDropMulti() / 100.0);
                }
            } else {
                if (last > hp) stepCatDmg += last - hp;
                // value of cats that died; cheap fodder (< 200c) is meant to die, so it doesn't count
                if (last > 0 && hp <= 0) { double pr = unitPrice.getOrDefault(e, 0.0); if (pr >= 200) stepLostValue += pr; else stepLostCheap += pr; }
            }
            lastHp.put(e, hp);
        }
        lastHp.keySet().removeIf(e -> !sb.le.contains(e));
        unitPrice.keySet().removeIf(e -> !sb.le.contains(e));
    }

    static String state(boolean acted) {
        StageBasis sb = ctrl.sb;
        StringBuilder s = new StringBuilder("{");
        StringBuilder ents = new StringBuilder("[");
        boolean first = true;
        for (Entity e : sb.le) {
            if (e.health <= 0) continue;
            int k = typeOf(e);
            if (!first) ents.append(",");
            first = false;
            ents.append("[").append(e.dire).append(",").append(k).append(",").append(Math.round(e.pos))
                .append(",").append(e.health).append(",").append(e.maxH)
                .append(",").append(System.identityHashCode(e)).append(",").append(Fight.phase(e))
                .append(",").append(Fight.kb(e) ? 1 : 0).append(",").append(Fight.cc(e)).append("]");
        }
        ents.append("]");
        // slot unit types: make sure every lineup form has a type entry (via a probe entity-less description)
        s.append("\"acted\":").append(acted)
         .append(",\"dmg\":").append(stepDmg).append(",\"catDmg\":").append(stepCatDmg)
         .append(",\"kills\":").append(stepKills).append(",\"bounty\":").append(stepBounty)
         .append(",\"lost\":").append(Math.round(stepLostValue))
         .append(",\"lost_cheap\":").append(Math.round(stepLostCheap))
         .append(",\"time\":").append(sb.time)
         .append(",\"result\":").append(result())
         .append(",\"money\":").append(sb.money / 100)
         .append(",\"maxMoney\":").append(sb.maxMoney / 100)
         .append(",\"workLv\":").append(sb.work_lv)
         .append(",\"upgradeCost\":").append(sb.upgradeCost / 100)
         .append(",\"cannon\":").append(sb.cannon).append(",\"maxCannon\":").append(sb.maxCannon)
         .append(",\"ebase\":[").append(sb.ebase.health).append(",").append(sb.ebase.maxH).append(",").append(sb.ebase.pos).append("]")
         .append(",\"ubase\":[").append(sb.ubase.health).append(",").append(sb.ubase.maxH).append(",").append(sb.ubase.pos).append("]")
         .append(",\"slots\":[");
        for (int k = 0; k < 10; k++) {
            int i = k / 5, j = k % 5;
            if (k > 0) s.append(",");
            s.append("[").append(sb.elu.price[i][j] < 0 ? -1 : sb.elu.price[i][j] / 100).append(",")
             .append(sb.elu.cool[i][j]).append(",").append(sb.elu.maxC[i][j]).append(",").append(slotType(i, j)).append("]");
        }
        s.append("],\"ents\":").append(ents);
        s.append(",\"triggers\":").append(pendingTriggers());
        s.append(",\"types\":[").append(String.join(",", newTypes)).append("]");
        newTypes.clear();
        return s.append("}").toString();
    }

    /**
     * Spawns that are waiting for the enemy base to drop below an HP threshold (e.g. the ItF Moon bosses).
     * One entry per threshold: [threshold %, has boss (0/1), enemy count (0 = endless), total HP, total DPS].
     */
    static String pendingTriggers() {
        StageBasis sb = ctrl.sb;
        EStage est = sb.est;
        if (est.s.trail) return "[]";
        float hpPct = sb.getEBHP();
        TreeMap<Integer, double[]> byT = new TreeMap<>(Collections.reverseOrder());
        SCDef.Line[] lines = est.s.data.getSimple();
        for (int i = 0; i < lines.length; i++) {
            SCDef.Line l = lines[i];
            int c0 = Math.min(l.castle_0, 100);
            if (c0 >= 100 || c0 <= 0 || l.castle_1 > c0 || hpPct <= c0) continue;
            Object ab = l.enemy == null ? null : l.enemy.get();
            if (!(ab instanceof Enemy)) continue;
            MaskEnemy de = ((Enemy) ab).de;
            double mult = l.multiple * 0.01 * est.mul, multAtk = l.mult_atk * 0.01 * est.mul;
            int n = Math.max(l.number, 0);
            int cnt = n == 0 ? 5 : n;
            double[] agg = byT.computeIfAbsent(c0, k -> new double[5]);
            agg[0] = c0;
            agg[1] = Math.max(agg[1], l.boss >= 1 ? 1 : 0);
            agg[2] += n == 0 ? 0 : n;
            agg[3] += de.getHp() * mult * cnt;
            agg[4] += de.allAtk() * multAtk * 30.0 / Math.max(de.getItv(), 1) * cnt;
        }
        StringBuilder out = new StringBuilder("[");
        for (double[] a : byT.values()) { if (out.length() > 1) out.append(","); out.append(json(a)); }
        return out.append("]").toString();
    }

    /** Type key for a lineup slot, built from a temporary entity of that form (not added to battle). */
    static final IdentityHashMap<Object, Integer> slotKeyCache = new IdentityHashMap<>();
    static int slotType(int i, int j) {
        EForm f = basis.lu.efs[i][j];
        if (f == null || ctrl.sb.elu.price[i][j] < 0) return -1;
        Integer c = slotKeyCache.get(f);
        if (c != null) return c;
        EUnit probe = f.getEntity(ctrl.sb, new int[]{i, j}, false, false);
        Integer existing = typeKey.get(probe.data);
        int k = existing != null ? existing : typeOf(probe);
        slotKeyCache.put(f, k);
        return k;
    }
}

/** Fight details BCU keeps private: attack phase, knockback, crowd control (read by reflection, cached). */
class Fight {
    static java.lang.reflect.Field atkm, atkTime, preTime, waitTime, kbTime;
    static {
        try {
            atkm = Entity.class.getDeclaredField("atkm"); atkm.setAccessible(true);
            Class<?> am = atkm.getType();
            atkTime = am.getDeclaredField("atkTime"); atkTime.setAccessible(true);
            preTime = am.getDeclaredField("preTime"); preTime.setAccessible(true);
            waitTime = Entity.class.getDeclaredField("waitTime"); waitTime.setAccessible(true);
            kbTime = Entity.class.getDeclaredField("kbTime"); kbTime.setAccessible(true);
        } catch (Exception ex) { throw new RuntimeException(ex); }
    }
    /** 0 = walking/idle, 1 = foreswing (attack started, hit not landed yet), 2 = backswing or waiting to attack again */
    static int phase(Entity e) {
        try {
            Object m = atkm.get(e);
            int at = atkTime.getInt(m), pt = preTime.getInt(m);
            if (at > 0) return pt > 0 ? 1 : 2;
            return waitTime.getInt(e) > 0 ? 2 : 0;
        } catch (Exception ex) { return 0; }
    }
    static boolean kb(Entity e) {
        try { return kbTime.getInt(e) > 0; } catch (Exception ex) { return false; }
    }
    /** bits: 1 = frozen (stop), 2 = slowed, 4 = weakened */
    static int cc(Entity e) {
        return (e.status[Data.P_STOP][0] > 0 ? 1 : 0) | (e.status[Data.P_SLOW][0] > 0 ? 2 : 0)
            | (e.status[Data.P_WEAK][0] > 0 ? 4 : 0);
    }
}
