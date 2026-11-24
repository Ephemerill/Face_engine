import QtQuick
import QtQuick.Controls.Basic
import "."

// The event feed (newest first), today's leaderboard and a small health card.
Item {
    id: page
    signal openPerson(int ident)
    property int filter: 0
    readonly property var groups: ["all", "people", "places", "activity", "system"]
    readonly property var h: svc.health || ({})
    readonly property var cam: h.camera || ({})
    readonly property var sc: svc.state.scene || ({})
    readonly property bool wide: width >= 900

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Events"
        subtitle: !svc.state.ready ? (backend.status === "running" ? "Event services aren't running" : "Starting…")
                  : !svc.state.eventsOn ? "The event log is off (Settings › Events & service)"
                  : "What happened, as it happens"
        Segmented {
            width: 400
            options: ["All", "People", "Places", "Activity", "System"]
            current: page.filter
            onPicked: (i) => { page.filter = i; list.follow = true; svc.setEventFilter(page.groups[i]) }
        }
    }

    Item {
        id: body
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.leftMargin: 18
        anchors.rightMargin: 18
        anchors.bottomMargin: 18

        // ---------------------------------------------------------------- feed
        Rectangle {
            id: feed
            x: 0
            y: 0
            width: page.wide ? body.width - side.width - 16 : body.width
            height: page.wide ? body.height : Math.max(120, body.height - side.height - 16)
            radius: 12
            color: Theme.group
            border.width: Theme.dark ? 0 : 0.5
            border.color: Theme.separator
            ListView {
                id: list
                anchors.left: parent.left
                anchors.right: parent.right
                anchors.top: parent.top
                anchors.margins: 6
                // bottom-to-top on an append-only model: the newest row is on top; sized to its content so a
                // short feed starts at the top rather than at the bottom
                height: Math.min(contentHeight, parent.height - 12)
                clip: true
                model: svc.events
                verticalLayoutDirection: ListView.BottomToTop
                boundsBehavior: Flickable.StopAtBounds
                // The list's end (the newest row) is its top. Keep the view there as rows arrive, unless the
                // user scrolled down into older events; scrolling back to the top resumes following.
                property bool follow: true
                function toNewest() { if (follow && count > 0) positionViewAtEnd() }
                onMovementEnded: follow = atYBeginning
                onCountChanged: Qt.callLater(toNewest)
                onHeightChanged: Qt.callLater(toNewest)
                Connections {
                    target: svc.events
                    function onRowsInserted() { Qt.callLater(list.toNewest) }
                    function onModelReset() { Qt.callLater(list.toNewest) }
                }
                ScrollBar.vertical: ScrollBar {
                    policy: ScrollBar.AsNeeded
                    onPressedChanged: if (!pressed) list.follow = list.atYBeginning
                }
                delegate: EventRow {
                    width: list.width
                    m: model
                    onOpenPerson: (id) => page.openPerson(id)
                }
            }
            EmptyState {
                anchors.centerIn: parent
                width: Math.min(parent.width - 40, 360)
                visible: svc.events.count === 0
                icon: "bell"
                title: page.filter === 0 ? "No events yet" : "Nothing in this category yet"
                text: "People coming and going, doors, places and activities appear here as they happen."
            }
        }

        // ---------------------------------------------------------------- right column
        Grid {
            id: side
            x: page.wide ? body.width - width : 0
            y: page.wide ? 0 : feed.height + 16
            width: page.wide ? 290 : body.width
            columns: page.wide ? 1 : 2
            spacing: 12
            readonly property real colW: page.wide ? 290 : (body.width - 12) / 2

            LeaderboardCard {
                width: side.colW
                onOpenPerson: (id) => page.openPerson(id)
            }
            Rectangle {
                width: side.colW
                height: hcol.implicitHeight + 24
                radius: 10
                color: Theme.group
                Column {
                    id: hcol
                    anchors.left: parent.left
                    anchors.right: parent.right
                    anchors.top: parent.top
                    anchors.margins: 12
                    spacing: 7
                    Row {
                        spacing: 6
                        Rectangle {
                            width: 8; height: 8; radius: 4
                            anchors.verticalCenter: parent.verticalCenter
                            color: page.h.state === "ok" ? Theme.green : page.h.state === "degraded" ? Theme.orange
                                   : page.h.state === "failed" ? Theme.red : Theme.gray
                        }
                        Text {
                            text: "System" + (page.h.state ? " · " + page.h.state : "")
                            font.family: Theme.font; font.pixelSize: 11; font.weight: Font.DemiBold
                            color: Theme.tertiary
                        }
                    }
                    Repeater {
                        model: [
                            { n: "Camera", v: page.cam.fps !== undefined ? Math.round(page.cam.fps) + " fps" + (page.cam.stalled ? " · stalled" : "") : "—" },
                            { n: "Reconnects", v: (page.cam.reconnects || 0) + " · " + (page.cam.stalls || 0) + " stalls" },
                            { n: "Objects", v: (page.sc.state || "off") + (page.sc.deviceLabel ? " · " + page.sc.deviceLabel : "") },
                            { n: "Events dropped", v: String(page.h.queues ? (page.h.queues.events_dropped || 0) : 0) }
                        ]
                        delegate: Item {
                            width: hcol.width
                            height: 16
                            Text {
                                text: modelData.n
                                font.family: Theme.font; font.pixelSize: 12
                                color: Theme.secondary
                                anchors.verticalCenter: parent.verticalCenter
                            }
                            Text {
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                width: Math.min(implicitWidth, parent.width - 110)
                                horizontalAlignment: Text.AlignRight
                                elide: Text.ElideRight
                                text: modelData.v
                                font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
                                color: Theme.text
                            }
                        }
                    }
                    Text {
                        width: hcol.width
                        visible: (page.h.reasons || []).length > 0
                        wrapMode: Text.WordWrap
                        text: (page.h.reasons || []).join(" · ")
                        font.family: Theme.font; font.pixelSize: 11
                        color: Theme.orange
                    }
                }
            }
        }
    }
}
