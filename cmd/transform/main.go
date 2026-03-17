package main

import (
	"context"
	"flag"
	"log"
	"os"
	"runtime"

	"github.com/kieran/fini-ml/internal/transform"
)

var defaultAllowedEventNames = []string{
	"jim-mining:server:toggleItem",
	"jim-catcafe:server:toggleItem",
	"jim-consumables:server:toggleItem",
	"jim-recycle:server:toggleItem",
	"jim-mechanic:server:toggleItem",
	"jim-burgershot:server:toggleItem",
	"jim-bars:server:toggleItem",
	"jim-multijobs:server:toggleItem",
	"jim-payments:server:toggleItem",
	"xmmx_letscookplus:server:toggleItem",
	"xmmx_bridge:server:toggleItem",
	"jim-mining:Crafting:GetItem",
	"jim-catcafe:Crafting:GetItem",
	"jim-popsdiner:Crafting:MakeItem",
	"jim-shops:ShopOpen",
	"jim-shops:GetItem",
	"ak47_inventory:buyItem",
	"jg-mechanic:server:buy-item",
	"jg-mechanic:client:input-shop-purchase-qty",
	"angelicxs-CivilianJobs:Server:GainItem",
	"angelicxs-CivilianJobs:Server:GainItemMaterial",
	"angelicxs-CivilianJobs:Server:CancelAction",
	"angelicxs-CivilianJobs:Server:Payment",
	"boii-consumables:sv:AddItem",
	"boii-moneylaunderer:sv:AddItem",
	"mt-restaurants:server:AddItem",
	"Pug:SV:AddItem",
	"nk:barbeque:addItem",
	"tvrpdrugs:server:addItem",
	"ez_lib:server:AddItem",
	"zat-snrbuns_shops:server:additem",
	"lusty94_smoking:server:returnItems",
	"qb-advancedrugs:giveItem",
	"solos-weed:server:itemadd",
	"Ranjit-EmsBag:Server:AddItem",
	"devcore_smokev2:server:AddItem",
	"boii-whitewidow:server:AddItem",
	"savana-restaurant:giveItem",
	"nrp-polaroid:server:items",
	"Pug:server:GiveChoppingItem",
	"it-lib:toggleItem",
	"jixel-farming:server:toggleItem",
	"drp-skateboard:server:toggleItem",
	"devcore_needs:server:AddItem",
	"apex_cluckinbell:client:addItem",
	"bike:addItem",
	"atmrobbery:server:giveMoney",
	"lom_cow_butcher:rewardItem",
	"hg-wheel:server:giveitem",
	"ak47_idcard:giveid",
	"zat-farming:server:GiveItem",
	"dsAdminMenu:giveWeapon",
	"newspaper:buy",
	"r_scripts-tuningV2:server:buyItem",
	"t1ger_lib:server:addItem",
	"matti-airsoft:giveItem",
	"horizon_paymentsystem:giveItem",
	"solos-joints:server:itemadd",
	"weedroll:additem",
	"kaves_drugsv2:server:giveItem",
	"qb-drugs:server:giveDrugs",
	"qb-trashsearch:server:givemoney",
	"uwucafe:addItem",
	"mt-UwUCafe:Server:AddItem",
	"camperv:server:giveItem",
	"QBCore:Server:AddItem",
	"qb-clothingbag:Server:AddItem",
	"ak4y-advancedFishing:addItem",
	"ak47_drugmanager:pickedupitem",
	"ak47_prospecting:sell",
	"wp-pocketbikes:server:AddItem",
	"ak4y-dailyWheel:giveItem",
	"cdn-fuel:station:server:Withdraw",
	"bt-cashregister:receiptSold",
	"delivery:giveRewardShoes",
	"wasabi_bridge:openShop",
	"ServerValidEmote",
	"esx:triggerServerCallback",
	"cw-prints:server:createBook",
	"cw-prints:server:createCard",
	"qb-diving:server:TakeCoral",
	"qb-crypto:server:ExchangeSuccess",
	"qb-drugs:server:giveDeliveryItems",
	"qb-fuel:stations:server:sellstation",
}

func main() {
	defaultWorkers := runtime.GOMAXPROCS(0)
	if defaultWorkers < 1 {
		defaultWorkers = 1
	}

	config := transform.Config{}
	config.AllowedEventNames = append([]string(nil), defaultAllowedEventNames...)
	flag.StringVar(&config.InputDir, "input-dir", "", "directory containing source .csv or .csv.gz files")
	flag.StringVar(&config.OutputPath, "output-path", "", "path to the output .csv or .csv.gz file")
	flag.IntVar(&config.Workers, "workers", defaultWorkers, "number of files to process concurrently")
	flag.IntVar(&config.QueueSize, "queue-size", defaultWorkers*4, "maximum number of transformed rows buffered between workers and the writer")
	flag.IntVar(&config.FlushRows, "flush-rows", 4096, "number of transformed rows to batch in memory before flushing to disk")
	flag.Int64Var(&config.LogInterval, "log-interval", 1000000, "emit a progress log every N rows read; set to 0 to disable")
	flag.IntVar(&config.MinPayloadBytes, "min-payload-bytes", 0, "only emit rows whose payload_json column is larger than this many bytes")
	flag.Parse()

	logger := log.New(os.Stderr, "transform: ", log.LstdFlags)
	stats, err := transform.Run(context.Background(), config, logger)
	if err != nil {
		logger.Fatal(err)
	}

	logger.Printf(
		"completed files_discovered=%d files_processed=%d files_skipped=%d rows_read=%d rows_written=%d output=%s",
		stats.FilesDiscovered,
		stats.FilesProcessed,
		stats.FilesSkipped,
		stats.RowsRead,
		stats.RowsWritten,
		stats.OutputPath,
	)
}
