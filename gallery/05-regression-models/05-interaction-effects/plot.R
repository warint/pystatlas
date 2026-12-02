# Interaction effects: the R equivalent of plot.py
# Simulated data, set in the context of Stojkov & Warin (2021) [stojkov2021credit]
# R and NumPy draw different random numbers, so the values differ slightly from the Python figure.
library(ggplot2)

set.seed(2021)

# Data: 400 country-years; inflows raise credit growth less as flexibility rises
n <- 400
df <- data.frame(inflows = rnorm(n, 4, 3), flex = rbeta(n, 1.5, 1.5))
df$credit <- with(df, 5 + 1.2 * inflows + 1.5 * flex - 1.3 * inflows * flex + rnorm(n, 0, 5))
model <- lm(credit ~ inflows * flex, data = df)
b <- coef(model)
V <- vcov(model)
t_crit <- qt(0.975, df.residual(model))
# (interactions::interact_plot() / johnson_neyman() are not installed: both panels are built by hand)

theme_panel <- theme_minimal(base_size = 11) +
  theme(plot.title = element_text(size = 12),
        panel.grid.minor = element_blank())

# Left: simple slopes of inflows at flexibility = mean − 1 SD, mean, mean + 1 SD
m <- mean(df$flex)
s <- sd(df$flex)
levels_f <- c(m - s, m, m + s)
keys <- sprintf("%s (%.2f): slope %+.2f", c("−1 SD", "Mean", "+1 SD"), levels_f,
                b["inflows"] + b["inflows:flex"] * levels_f)
x <- seq(min(df$inflows), max(df$inflows), length.out = 100)
slopes <- do.call(rbind, lapply(1:3, function(k) {
  nd <- data.frame(inflows = x, flex = levels_f[k])
  pr <- predict(model, nd, interval = "confidence")
  data.frame(nd, fit = pr[, "fit"], lwr = pr[, "lwr"], upr = pr[, "upr"], key = keys[k])
}))
slopes$key <- factor(slopes$key, keys)
pal <- setNames(c("#5AC8FA", "#007AFF", "#AF52DE"), keys)

p1 <- ggplot(slopes, aes(inflows)) +
  geom_point(data = df, aes(inflows, credit), size = 0.9, colour = "#C7C7CC", alpha = 0.6) +
  geom_ribbon(aes(ymin = lwr, ymax = upr, fill = key), alpha = 0.15) +
  geom_line(aes(y = fit, colour = key), linewidth = 1.1) +
  scale_colour_manual("Exchange-rate flexibility", values = pal) +
  scale_fill_manual("Exchange-rate flexibility", values = pal) +
  coord_cartesian(ylim = c(NA, max(df$credit) + 14)) +
  labs(title = "Simple slopes of inflows at three regimes",
       x = "Net capital inflows (% of GDP)", y = "Domestic credit growth (%)") +
  theme_panel +
  theme(legend.position = "inside", legend.position.inside = c(0.02, 0.98),
        legend.justification = c(0, 1), legend.key.height = unit(0.9, "lines"),
        legend.background = element_rect(fill = "white", colour = "#E5E5EA", linewidth = 0.3))

# Right: Johnson–Neyman — marginal effect of inflows across flexibility, with 95% CI
jn <- data.frame(flex = seq(min(df$flex), max(df$flex), length.out = 400))
jn$eff <- b["inflows"] + b["inflows:flex"] * jn$flex
jn$se <- sqrt(V["inflows", "inflows"] + 2 * jn$flex * V["inflows", "inflows:flex"] +
                jn$flex^2 * V["inflows:flex", "inflows:flex"])
jn$lo <- jn$eff - t_crit * jn$se
jn$hi <- jn$eff + t_crit * jn$se
sig <- jn$lo > 0 | jn$hi < 0
jn$band <- factor(ifelse(sig, "p < .05", "n.s."), c("p < .05", "n.s."))
jn$run <- cumsum(c(1, diff(sig) != 0))                  # one ribbon per run of (non-)significance
jns <- jn$flex[-1][diff(sig) != 0]                       # where significance switches
share <- mean(df$flex < jns[1])

p2 <- ggplot(jn, aes(flex)) +
  geom_hline(yintercept = 0, colour = "#8E8E93", linetype = "dashed") +
  geom_ribbon(aes(ymin = lo, ymax = hi, fill = band, alpha = band, group = run)) +
  geom_line(aes(y = eff), colour = "#1D1D1F", linewidth = 0.9) +
  geom_vline(xintercept = jns, colour = "#007AFF", linetype = "dotted") +
  annotate("text", x = jns - 0.015, y = Inf, vjust = 1.3, hjust = 1, size = 3.3, colour = "#007AFF",
           label = sprintf("Johnson–Neyman point\nflexibility = %.2f", jns)) +
  geom_rug(data = df, aes(x = flex), sides = "b", colour = "#8E8E93", alpha = 0.4,
           length = unit(0.02, "npc")) +
  scale_fill_manual(NULL, values = c("p < .05" = "#007AFF", "n.s." = "#AEAEB2")) +
  scale_alpha_manual(NULL, values = c("p < .05" = 0.18, "n.s." = 0.3)) +
  labs(title = sprintf("Significantly positive below %.2f (%.0f%% of country-years)", jns[1], 100 * share),
       x = "Exchange-rate flexibility (moderator, 0 = peg, 1 = float)",
       y = "Credit growth points per +1 pp of inflows") +
  theme_panel +
  theme(legend.position = "inside", legend.position.inside = c(0.02, 0.08),
        legend.justification = c(0, 0),
        legend.background = element_rect(fill = "white", colour = "#E5E5EA", linewidth = 0.3))

# Both panels side by side under one title and statistical subtitle (plain ggplot2)
p_int <- summary(model)$coefficients["inflows:flex", "Pr(>|t|)"]
p_txt <- if (p_int < 0.001) "p < .001" else sprintf("p = %.3f", p_int)
p <- ggplot() +
  annotation_custom(ggplotGrob(p1), xmin = 0, xmax = 0.5, ymin = 0, ymax = 1) +
  annotation_custom(ggplotGrob(p2), xmin = 0.5, xmax = 1, ymin = 0, ymax = 1) +
  coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
  labs(title = "Capital inflows feed credit growth under pegs, much less under floats",
       subtitle = sprintf("OLS · n = %d country-years (simulated) · inflows × flexibility: β = %.2f, t(%d) = %.2f, %s · R² = %.2f · bands = 95%% CI",
                          nobs(model), b["inflows:flex"], df.residual(model),
                          summary(model)$coefficients["inflows:flex", "t value"], p_txt,
                          summary(model)$r.squared)) +
  theme_void(base_size = 11) +
  theme(plot.title = element_text(face = "bold", size = 14),
        plot.title.position = "plot",
        plot.subtitle = element_text(size = 9, colour = "#6E6E73", margin = margin(t = 2, b = 6)),
        plot.background = element_rect(fill = "white", colour = NA),
        plot.margin = margin(8, 8, 4, 8))
print(p)
